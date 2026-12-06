"""Event-driven backtester for the 15m long/short liquidity-sweep strategies.

Execution model
---------------
* Signals are generated only from closed confirmation candles and are queued for
  the next 15m bar.  No later candle influences an earlier decision.
* A post-only SELL rests above the current market and a post-only BUY rests
  below it. The backtest fills the maker entry only when the next bar opens on
  the correct side of the limit and subsequently trades through it. When that
  does not happen, a market fallback is simulated at the next bar's open, but
  only if it is within ``MAX_SLIPPAGE_PCT`` of the signal price.
* Exit resolution is deliberately pessimistic: if a bar touches both the stop
  and a take-profit, the stop is assumed to have been hit first.  This avoids
  optimistic same-bar assumptions and is important when tuning on 15m data.
* Fees are maker on resting entries and take-profits, taker on market fallbacks
  and stop exits.  Slippage is applied against the position on taker fills.

The simulator handles a portfolio across symbols and sides, including the
configured position cap, 24h rolling drawdown halt, and consecutive-stop-out
cooldown.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from config import Settings, load_settings
from data import fetch_and_store, load_ohlcv
from reporter import build_backtest_report, generate_report
from risk_manager import (
    MarketConstraints,
    RiskConfig,
    RiskManager,
    estimated_fee,
    normalized_stop_for_side,
    round_to_tick,
)
from state_store import ExitFill, Trade
from strategy import (
    Signal,
    StrategyParams,
    detect_signals,
    normalize_ohlcv,
)
from telemetry import FunnelCounters


@dataclass
class BacktestResult:
    metrics: dict[str, Any]
    trades: list[Trade]
    equity_curve: pd.DataFrame
    output_dir: Path
    funnel: FunnelCounters = field(default_factory=FunnelCounters)
    run_config: dict[str, Any] = field(default_factory=dict)

    def save(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = self.output_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(self.metrics, indent=2, default=str, allow_nan=False),
            encoding="utf-8",
        )
        self.equity_curve.to_csv(self.output_dir / "equity_curve.csv", index=False)
        _trade_log(self.trades).to_csv(self.output_dir / "trades.csv", index=False)
        _exit_log(self.trades).to_csv(self.output_dir / "exits.csv", index=False)
        (self.output_dir / "summary.md").write_text(
            _summary_markdown(self.metrics), encoding="utf-8"
        )
        (self.output_dir / "funnel.json").write_text(
            json.dumps(self.funnel.as_dict(), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        (self.output_dir / "trades.json").write_text(
            json.dumps(
                [trade.model_dump(mode="json") for trade in self.trades],
                indent=2,
                default=str,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        (self.output_dir / "run_config.json").write_text(
            json.dumps(self.run_config, indent=2, default=str, allow_nan=False),
            encoding="utf-8",
        )


@dataclass
class _PendingEntry:
    signal: Signal
    target_time: pd.Timestamp


class Backtester:
    """Portfolio-level event-driven simulator."""

    def __init__(
        self,
        *,
        settings: Settings,
        frames: dict[str, dict[str, pd.DataFrame]],
        symbols: list[str],
        start: datetime | None = None,
        end: datetime | None = None,
    ):
        self.settings = settings
        self.symbols = symbols
        self.frames = frames
        self.start = _utc(start) if start else None
        self.end = _utc(end) if end else None
        self.params = StrategyParams(**settings.strategy_params())
        self.sides = tuple(
            side
            for side, enabled in (
                ("short", settings.enable_short_strategy),
                ("long", settings.enable_long_strategy),
            )
            if enabled
        )
        self.risk = RiskManager(RiskConfig.from_settings(settings))

        self.constraints = {
            symbol: MarketConstraints(
                symbol=symbol,
                amount_step=settings.backtest_default_amount_step,
                price_step=settings.backtest_default_price_step,
                min_amount=settings.backtest_default_min_amount,
                min_notional=settings.backtest_default_min_notional,
            )
            for symbol in symbols
        }

        self.cash = float(settings.backtest_initial_equity)
        self.equity = self.cash
        self.positions: dict[str, Trade] = {}
        self.pending: dict[str, _PendingEntry] = {}
        self.closed_trades: list[Trade] = []
        self.equity_history: list[tuple[datetime, float]] = []
        self.equity_rows: list[dict[str, Any]] = []
        self.funnel = FunnelCounters()

        self.halt_until: datetime | None = None
        self.cooldown_until: datetime | None = None
        self.consecutive_losses = 0
        self._trade_counter = 0
        self._signals: dict[str, dict[pd.Timestamp, Signal]] = {}
        self._rows: dict[str, dict[pd.Timestamp, pd.Series]] = {}
        self._bar_indices: dict[str, pd.DatetimeIndex] = {}
        self._timeframes: pd.DatetimeIndex | None = None

    # ------------------------------------------------------------------- run
    def run(self) -> BacktestResult:
        self._prepare()
        assert self._timeframes is not None
        for timestamp in self._timeframes:
            self._on_bar_open(timestamp)
        self._close_all_at_end()
        equity_curve = self._build_equity_curve()
        metrics = self._metrics(equity_curve)
        return BacktestResult(
            metrics=metrics,
            trades=self.closed_trades,
            equity_curve=equity_curve,
            output_dir=Path("."),
            funnel=self.funnel,
            run_config=self._run_config(),
        )

    def _run_config(self) -> dict[str, Any]:
        return {
            "mode": "backtest",
            "initial_equity": self.settings.backtest_initial_equity,
            "symbols": self.symbols,
            "maker_fee": self.settings.backtest_maker_fee,
            "taker_fee": self.settings.backtest_taker_fee,
            "slippage_pct": self.settings.backtest_slippage_pct,
            "strategy": self.settings.strategy_params(),
        }

    def _prepare(self) -> None:
        all_times: set[pd.Timestamp] = set()
        for symbol in self.symbols:
            df15 = normalize_ohlcv(self.frames[symbol]["15m"], name=f"{symbol} 15m")
            df1h = normalize_ohlcv(self.frames[symbol]["1h"], name=f"{symbol} 1h")
            self.frames[symbol] = {"15m": df15, "1h": df1h}
            self._rows[symbol] = {timestamp: row for timestamp, row in df15.iterrows()}
            self._bar_indices[symbol] = df15.index
            all_times.update(self._rows[symbol].keys())
            signals = detect_signals(
                df15,
                df1h,
                self.params,
                symbol=symbol,
                telemetry=self.funnel,
                telemetry_from=(pd.Timestamp(self.start) if self.start else None),
                sides=self.sides,
            )
            self._signals[symbol] = {signal.signal_time: signal for signal in signals}

        # Keep the timezone.  Converting through numpy datetime64 would silently
        # strip UTC and break every lookup against the tz-aware index.
        index = pd.DatetimeIndex(sorted(all_times), tz="UTC")
        if self.start is not None:
            index = index[index >= pd.Timestamp(self.start)]
        if self.end is not None:
            index = index[index <= pd.Timestamp(self.end)]
        self._timeframes = index
        self.equity_rows.append(
            {
                "timestamp": (
                    index[0] - self.params.entry_delta if len(index) else pd.Timestamp.now(tz="UTC")
                ),
                "equity": self.equity,
                "cash": self.cash,
                "open_positions": 0,
                "drawdown_pct": 0.0,
            }
        )

    def _on_bar_open(self, timestamp: pd.Timestamp) -> None:
        now = timestamp.to_pydatetime().astimezone(UTC)
        close_time = now + self.params.entry_delta
        self.funnel.cycles += 1

        # 1) Fill entries queued at the previous close.
        for symbol in sorted(list(self.pending.keys())):
            pending = self.pending[symbol]
            if pending.target_time < timestamp:
                self.pending.pop(symbol, None)
                continue
            if pending.target_time > timestamp:
                continue
            row = self._rows[symbol].get(timestamp)
            self.pending.pop(symbol, None)
            if row is None:
                continue
            if self._entries_blocked(close_time):
                continue
            self._try_entry(pending.signal, row, now)

        # 2) Manage exits on this bar.  Entries and exits can both happen in the
        #    same bar; the stop is checked before any take-profit.
        for symbol, trade in list(self.positions.items()):
            row = self._rows[symbol].get(timestamp)
            if row is None:
                continue
            self._process_exits(trade, row, now)
            if trade.status == "closed":
                self.positions.pop(symbol, None)

        # 3) Mark equity at the close and maintain rolling risk windows.
        self._mark_equity(close_time)
        self._handle_risk_windows(close_time)

        # 4) Queue setups created by this bar's close for the next bar.
        next_target = timestamp + self.params.entry_delta
        for symbol in self.symbols:
            signal = self._signals[symbol].get(close_time)
            if signal is None:
                continue
            if symbol in self.positions or symbol in self.pending:
                self.funnel.record_block("existing_position", symbol=symbol)
                continue
            block_reason = self._entry_block_reason(close_time)
            if block_reason is not None:
                self.funnel.record_block(block_reason, symbol=symbol)
                continue
            if len(self.positions) + len(self.pending) >= self.settings.max_concurrent_positions:
                self.funnel.record_block("max_positions", symbol=symbol)
                continue
            self.pending[symbol] = _PendingEntry(signal=signal, target_time=next_target)

    # --------------------------------------------------------------- entries
    def _entry_block_reason(self, now: datetime) -> str | None:
        if self.halt_until is not None and now < self.halt_until:
            return "kill_switch"
        if self.cooldown_until is not None and now < self.cooldown_until:
            return "cooldown"
        return None

    def _entries_blocked(self, now: datetime) -> bool:
        return self._entry_block_reason(now) is not None

    def _try_entry(
        self,
        signal: Signal,
        bar: pd.Series,
        now: datetime,
    ) -> None:
        symbol = signal.symbol
        side = signal.side
        constraints = self.constraints[symbol]
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        intended = signal.entry_reference
        max_slip = self.settings.max_slippage_pct

        if side == "short":
            limit = round_to_tick(
                intended * (1.0 - self.settings.entry_limit_offset_pct),
                constraints.price_step,
                rounding="down",
            )
        else:
            limit = round_to_tick(
                intended * (1.0 + self.settings.entry_limit_offset_pct),
                constraints.price_step,
                rounding="up",
            )
        stop = normalized_stop_for_side(signal.stop_price, constraints.price_step, side)
        if (side == "short" and stop <= limit) or (side == "long" and stop >= limit):
            self.funnel.record_block("sizing", symbol=symbol)
            return

        # A resting post-only short fills when price trades up through its
        # limit; a resting post-only long fills when price trades down through
        # its limit. Both require the open to be on the correct side of the
        # resting order.
        maker_fill = open_price < limit <= high if side == "short" else low <= limit < open_price
        if maker_fill:
            entry_price = limit
            was_maker = True
        else:
            # Approximately the 60-second fallback: use the bar open; never use
            # the bar's later close to decide an entry at that close.
            self.funnel.record_limit_timeout(symbol=symbol)
            slip = self.settings.backtest_slippage_pct
            entry_price = open_price * (1.0 - slip if side == "short" else 1.0 + slip)
            was_maker = False
            if abs(open_price - intended) / intended > max_slip:
                self.funnel.record_entry_not_filled(symbol=symbol)
                return

        used_margin = sum(
            (trade.entry_price * trade.remaining_qty) / self.settings.max_leverage
            for trade in self.positions.values()
            if trade.status == "open"
        )
        available_equity = max(0.0, self.equity - used_margin)
        sizing = self.risk.size_position(
            equity_usdt=available_equity,
            entry_price=entry_price,
            stop_price=stop,
            constraints=constraints,
            side=side,
        )
        if not sizing.accepted:
            self.funnel.record_block("sizing", symbol=symbol)
            return
        try:
            self.risk.build_exit_plan(
                qty=sizing.qty,
                entry_price=entry_price,
                stop_price=stop,
                constraints=constraints,
                side=side,
            )
        except Exception:
            self.funnel.record_block("sizing", symbol=symbol)
            return

        fee_rate = (
            self.settings.backtest_maker_fee if was_maker else self.settings.backtest_taker_fee
        )
        entry_fee = estimated_fee(price=entry_price, qty=sizing.qty, rate=fee_rate)
        self._trade_counter += 1
        trade = Trade(
            id=f"bt-{self._trade_counter:06d}",
            symbol=symbol,
            side=side,
            mode="backtest",
            status="open",
            signal_id=signal.signal_id,
            signal_time=_utc(signal.signal_time),
            opened_at=now,
            signal_entry_reference=signal.entry_reference,
            swing_high=signal.swing_high,
            swing_low=signal.swing_low,
            sweep_high=signal.sweep_high,
            sweep_low=signal.sweep_low,
            atr=signal.atr,
            upper_wick=signal.upper_wick,
            lower_wick=signal.lower_wick,
            body=signal.body,
            wick_body_ratio=(
                signal.upper_wick_body_ratio if side == "short" else signal.lower_wick_body_ratio
            ),
            close_position=signal.close_position,
            confirmation_mode=signal.confirmation_mode,
            sweep_volume_ratio=signal.sweep_volume_ratio,
            confirmation_volume_ratio=signal.confirmation_volume_ratio,
            entry_order_ids=[],
            entry_order_id="",
            entry_price=entry_price,
            entry_fee=entry_fee,
            entry_was_maker=was_maker,
            entry_slippage_cost=max(
                0.0,
                ((intended - entry_price) if side == "short" else (entry_price - intended))
                * sizing.qty,
            ),
            qty=sizing.qty,
            remaining_qty=sizing.qty,
            initial_stop=stop,
            stop_price=stop,
            stop_distance=(stop - entry_price if side == "short" else entry_price - stop),
        )
        try:
            plan = self.risk.build_exit_plan(
                qty=sizing.qty,
                entry_price=entry_price,
                stop_price=stop,
                constraints=constraints,
                side=side,
            )
        except Exception:
            return
        trade.tp1_price = plan.tp1_price
        trade.tp2_price = plan.tp2_price
        trade.tp1_qty = plan.tp1_qty
        trade.tp2_qty = plan.tp2_qty
        trade.breakeven_price = plan.breakeven_price

        self.cash -= entry_fee
        self.positions[symbol] = trade
        self.funnel.record_entry(used_market=not was_maker, symbol=symbol)
        # Exit processing for this bar happens exactly once, in step 2 of
        # _on_bar_open(), so a new position is checked for an intrabar stop
        # without being processed twice.

    # ----------------------------------------------------------------- exits
    def _process_exits(self, trade: Trade, bar: pd.Series, now: datetime) -> None:
        if trade.status != "open" or trade.remaining_qty <= 0:
            return
        close_time = now + self.params.entry_delta
        high = float(bar["high"])
        low = float(bar["low"])
        open_price = float(bar["open"])
        trade.observe_price(high)
        trade.observe_price(low)

        # Pessimistic resolution: the stop wins if both sides are touched.
        stop_touched = (
            high >= trade.stop_price if trade.side == "short" else low <= trade.stop_price
        )
        if stop_touched:
            reference = trade.stop_price
            if trade.side == "short":
                fill = max(reference, open_price) * (1.0 + self.settings.backtest_slippage_pct)
            else:
                fill = min(reference, open_price) * (1.0 - self.settings.backtest_slippage_pct)
            reason = "stop_loss" if not trade.tp1_hit else "breakeven_stop"
            self._exit_remainder(
                trade,
                price=fill,
                reason=reason,
                now=close_time,
                taker=True,
                reference_price=reference,
            )
            self._close_trade(trade, reason=reason, now=close_time)
            return

        tp1_touched = low <= trade.tp1_price if trade.side == "short" else high >= trade.tp1_price
        if not trade.tp1_hit and tp1_touched:
            qty = min(trade.tp1_qty, trade.remaining_qty)
            self._add_exit(
                trade,
                price=trade.tp1_price,
                qty=qty,
                reason="tp1",
                now=close_time,
                taker=False,
                reference_price=trade.tp1_price,
            )
            trade.tp1_hit = True
            trade.stop_price = trade.breakeven_price
            if trade.remaining_qty <= 0:
                self._close_trade(trade, reason="take_profit_2", now=close_time)
                return
            # Pessimistic same-bar path after TP1: if the bar also traded back
            # above the new breakeven stop, assume the stop was hit before TP2.
            be_touched = (
                high >= trade.stop_price if trade.side == "short" else low <= trade.stop_price
            )
            if be_touched:
                reference = trade.stop_price
                if trade.side == "short":
                    fill = max(reference, open_price) * (1.0 + self.settings.backtest_slippage_pct)
                else:
                    fill = min(reference, open_price) * (1.0 - self.settings.backtest_slippage_pct)
                self._exit_remainder(
                    trade,
                    price=fill,
                    reason="breakeven_stop",
                    now=close_time,
                    taker=True,
                    reference_price=reference,
                )
                self._close_trade(trade, reason="breakeven_stop", now=close_time)
                return

        tp2_touched = low <= trade.tp2_price if trade.side == "short" else high >= trade.tp2_price
        if trade.tp1_hit and tp2_touched:
            self._exit_remainder(
                trade,
                price=trade.tp2_price,
                reason="take_profit_2",
                now=close_time,
                taker=False,
                reference_price=trade.tp2_price,
            )
            self._close_trade(trade, reason="take_profit_2", now=close_time)

    def _exit_remainder(
        self,
        trade: Trade,
        *,
        price: float,
        reason: str,
        now: datetime,
        taker: bool,
        reference_price: float | None = None,
    ) -> None:
        if trade.remaining_qty <= 0:
            return
        self._add_exit(
            trade,
            price=price,
            qty=trade.remaining_qty,
            reason=reason,
            now=now,
            taker=taker,
            reference_price=reference_price,
        )

    def _add_exit(
        self,
        trade: Trade,
        *,
        price: float,
        qty: float,
        reason: str,
        now: datetime,
        taker: bool,
        reference_price: float | None = None,
    ) -> None:
        if qty <= 0:
            return
        rate = self.settings.backtest_taker_fee if taker else self.settings.backtest_maker_fee
        fee = estimated_fee(price=price, qty=qty, rate=rate)
        direction = 1.0 if trade.side == "short" else -1.0
        self.cash += (trade.entry_price - price) * qty * direction - fee
        slippage_cost = 0.0
        if reference_price is not None and reference_price > 0:
            adverse = price - reference_price if trade.side == "short" else reference_price - price
            slippage_cost = max(0.0, adverse * qty)
        trade.add_exit(
            ExitFill(
                price=price,
                qty=qty,
                fee=fee,
                reason=reason,
                timestamp=now,
                fee_kind="taker" if taker else "maker",
                slippage_cost=slippage_cost,
                reference_price=reference_price,
            )
        )

    def _close_trade(self, trade: Trade, *, reason: str, now: datetime) -> None:
        if trade.status == "closed":
            return
        trade.status = "closed"
        trade.close_reason = reason
        trade.closed_at = now
        trade.remaining_qty = 0.0
        if not any(existing.id == trade.id for existing in self.closed_trades):
            self.closed_trades.append(trade)
        update = self.risk.on_trade_closed(
            now=now,
            previous_consecutive_losses=self.consecutive_losses,
            is_stop_out_loss=bool(reason == "stop_loss" and not trade.tp1_hit),
        )
        self.consecutive_losses = update.consecutive_losses
        if update.cooldown_until is not None:
            self.cooldown_until = update.cooldown_until

    def _row_asof(self, symbol: str, timestamp: pd.Timestamp) -> pd.Series | None:
        """Latest available bar at or before ``timestamp`` for a symbol."""

        index = self._bar_indices.get(symbol)
        if index is None or len(index) == 0:
            return None
        position = int(index.searchsorted(timestamp, side="right")) - 1
        if position < 0:
            return None
        return self.frames[symbol]["15m"].iloc[position]

    # ------------------------------------------------------------------ risk
    def _mark_equity(self, close_time: datetime) -> None:
        unrealized = 0.0
        for symbol, trade in self.positions.items():
            if trade.status != "open":
                continue
            row = self._row_asof(symbol, pd.Timestamp(close_time - self.params.entry_delta))
            if row is None:
                continue
            direction = 1.0 if trade.side == "short" else -1.0
            unrealized += (
                (trade.entry_price - float(row["close"])) * trade.remaining_qty * direction
            )
        self.equity = self.cash + unrealized
        self.equity_history.append((close_time, self.equity))
        cutoff = close_time - timedelta(hours=48)
        if len(self.equity_history) > 2_000:
            self.equity_history = [(ts, value) for ts, value in self.equity_history if ts >= cutoff]
        peak = max(
            (value for ts, value in self.equity_history if ts >= close_time - timedelta(hours=24)),
            default=self.equity,
        )
        dd = (self.equity / peak - 1.0) if peak > 0 else 0.0
        self.equity_rows.append(
            {
                "timestamp": pd.Timestamp(close_time),
                "equity": self.equity,
                "cash": self.cash,
                "open_positions": len(self.positions),
                "drawdown_pct": dd,
            }
        )

    def _handle_risk_windows(self, close_time: datetime) -> None:
        if self.halt_until is not None and close_time >= self.halt_until:
            self.halt_until = None
            self.equity_history = [(close_time, self.equity)]
        if self.cooldown_until is not None and close_time >= self.cooldown_until:
            self.cooldown_until = None

        if self.halt_until is not None:
            return
        history = [
            (ts, value)
            for ts, value in self.equity_history
            if ts >= close_time - timedelta(hours=24)
        ]
        result = self.risk.evaluate_daily_drawdown(
            equity_now=self.equity,
            equity_history=history,
            now=close_time,
        )
        if not result.triggered:
            return
        self.halt_until = self.risk.kill_switch_until(close_time)
        self.pending.clear()
        if self.settings.daily_drawdown_close_positions:
            for symbol, trade in list(self.positions.items()):
                if trade.status != "open":
                    self.positions.pop(symbol, None)
                    continue
                row = self._row_asof(symbol, pd.Timestamp(close_time - self.params.entry_delta))
                reference = float(row["close"]) if row is not None else trade.entry_price
                slip = self.settings.backtest_slippage_pct
                price = reference * (1.0 - slip if trade.side == "short" else 1.0 + slip)
                self._exit_remainder(
                    trade,
                    price=price,
                    reason="daily_kill_switch",
                    now=close_time,
                    taker=True,
                    reference_price=reference,
                )
                self._close_trade(trade, reason="daily_kill_switch", now=close_time)
                self.positions.pop(symbol, None)
            # Recompute equity after forced closes.
            self.equity = self.cash
            if self.equity_rows:
                self.equity_rows[-1]["equity"] = self.equity
                self.equity_rows[-1]["cash"] = self.cash
                self.equity_rows[-1]["open_positions"] = 0
            if self.equity_history:
                self.equity_history[-1] = (close_time, self.equity)

    def _close_all_at_end(self) -> None:
        if not self.positions:
            return
        last_time = (
            self._timeframes[-1].to_pydatetime().astimezone(UTC)
            if self._timeframes is not None and len(self._timeframes)
            else datetime.now(UTC)
        )
        close_time = last_time + self.params.entry_delta
        for symbol, trade in list(self.positions.items()):
            row = self._row_asof(symbol, last_time)
            reference = float(row["close"]) if row is not None else trade.entry_price
            slip = self.settings.backtest_slippage_pct
            price = reference * (1.0 - slip if trade.side == "short" else 1.0 + slip)
            self._exit_remainder(
                trade,
                price=price,
                reason="end_of_data",
                now=close_time,
                taker=True,
                reference_price=reference,
            )
            self._close_trade(trade, reason="end_of_data", now=close_time)
            self.positions.pop(symbol, None)
        self.equity = self.cash
        if self.equity_rows:
            self.equity_rows[-1]["equity"] = self.equity
            self.equity_rows[-1]["cash"] = self.cash
            self.equity_rows[-1]["open_positions"] = 0

    # --------------------------------------------------------------- metrics
    def _build_equity_curve(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.equity_rows)
        if frame.empty:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "equity",
                    "cash",
                    "open_positions",
                    "drawdown_pct",
                ]
            )
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame

    def _metrics(self, equity_curve: pd.DataFrame) -> dict[str, Any]:
        initial = self.settings.backtest_initial_equity
        final = float(equity_curve["equity"].iloc[-1]) if not equity_curve.empty else initial
        total_return_pct = (final / initial - 1.0) * 100.0
        wins = [trade for trade in self.closed_trades if trade.realized_pnl > 0]
        losses = [trade for trade in self.closed_trades if trade.realized_pnl < 0]
        gross_profit = sum(trade.realized_pnl for trade in wins)
        gross_loss = sum(trade.realized_pnl for trade in losses)
        profit_factor = (
            gross_profit / abs(gross_loss)
            if gross_loss < 0
            else (float("inf") if gross_profit > 0 else 0.0)
        )
        r_values = [trade.r_multiple for trade in self.closed_trades]
        max_drawdown_pct = 0.0
        if not equity_curve.empty:
            values = equity_curve["equity"].to_numpy(dtype=float)
            peaks = np.maximum.accumulate(values)
            drawdowns = np.divide(
                values - peaks,
                peaks,
                out=np.zeros_like(values),
                where=peaks > 0,
            )
            max_drawdown_pct = abs(float(drawdowns.min() * 100.0))

        sharpe = 0.0
        if not equity_curve.empty:
            series = equity_curve.set_index("timestamp")["equity"].astype(float)
            daily = series.resample("1D").last().dropna()
            returns = daily.pct_change().dropna()
            if len(returns) > 1 and float(returns.std(ddof=1)) > 0:
                sharpe = float(
                    returns.mean()
                    / returns.std(ddof=1)
                    * math.sqrt(self.settings.backtest_days_per_year)
                )

        total_fees = sum(
            trade.entry_fee + sum(f.fee for f in trade.exits) for trade in self.closed_trades
        )
        metrics: dict[str, Any] = {
            "initial_equity": round(initial, 8),
            "final_equity": round(final, 8),
            "total_return_pct": round(total_return_pct, 4),
            "trades": len(self.closed_trades),
            "short_trades": sum(1 for trade in self.closed_trades if trade.side == "short"),
            "long_trades": sum(1 for trade in self.closed_trades if trade.side == "long"),
            "short_win_rate_pct": _side_win_rate(self.closed_trades, "short"),
            "long_win_rate_pct": _side_win_rate(self.closed_trades, "long"),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(
                (len(wins) / len(self.closed_trades) * 100.0) if self.closed_trades else 0.0,
                4,
            ),
            "profit_factor": _json_safe_number(profit_factor),
            "expectancy_r": round(float(np.mean(r_values)), 4) if r_values else 0.0,
            "average_r": round(float(np.mean(r_values)), 4) if r_values else 0.0,
            "max_drawdown_pct": round(max_drawdown_pct, 4),
            "sharpe_ratio": round(sharpe, 4),
            "gross_profit": round(gross_profit, 8),
            "gross_loss": round(gross_loss, 8),
            "total_fees": round(total_fees, 8),
            "consecutive_losses": self.consecutive_losses,
            "start": str(equity_curve["timestamp"].iloc[0]) if not equity_curve.empty else None,
            "end": str(equity_curve["timestamp"].iloc[-1]) if not equity_curve.empty else None,
            "symbols": self.symbols,
            "confirmation_mode": self.params.confirmation_mode,
            "long_confirmation_mode": self.params.long_confirmation_mode,
            "sides": list(self.sides),
            "maker_fee": self.settings.backtest_maker_fee,
            "taker_fee": self.settings.backtest_taker_fee,
            "slippage_pct": self.settings.backtest_slippage_pct,
        }
        return metrics


def _side_win_rate(trades: list[Trade], side: str) -> float:
    selected = [trade for trade in trades if trade.side == side]
    if not selected:
        return 0.0
    return round(
        sum(1 for trade in selected if trade.realized_pnl > 0) / len(selected) * 100.0,
        4,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


TRADE_LOG_COLUMNS = [
    "trade_id",
    "symbol",
    "side",
    "signal_time",
    "opened_at",
    "closed_at",
    "entry_price",
    "initial_stop",
    "tp1_price",
    "tp2_price",
    "qty",
    "remaining_qty",
    "entry_was_maker",
    "tp1_hit",
    "realized_pnl",
    "r_multiple",
    "close_reason",
    "needs_review",
    "signal_entry_reference",
    "swing_high",
    "swing_low",
    "sweep_high",
    "sweep_low",
    "atr",
    "upper_wick",
    "lower_wick",
    "body",
    "wick_body_ratio",
    "close_position",
    "confirmation_mode",
    "sweep_volume_ratio",
    "confirmation_volume_ratio",
    "entry_slippage_cost",
    "mae_r",
    "mfe_r",
]
EXIT_LOG_COLUMNS = [
    "trade_id",
    "symbol",
    "timestamp",
    "price",
    "qty",
    "fee",
    "fee_kind",
    "slippage_cost",
    "reference_price",
    "reason",
]


def _trade_log(trades: Iterable[Trade]) -> pd.DataFrame:
    rows = []
    for trade in trades:
        rows.append(
            {
                "trade_id": trade.id,
                "symbol": trade.symbol,
                "side": trade.side,
                "signal_time": trade.signal_time,
                "opened_at": trade.opened_at,
                "closed_at": trade.closed_at,
                "entry_price": trade.entry_price,
                "initial_stop": trade.initial_stop,
                "tp1_price": trade.tp1_price,
                "tp2_price": trade.tp2_price,
                "qty": trade.qty,
                "remaining_qty": trade.remaining_qty,
                "entry_was_maker": trade.entry_was_maker,
                "tp1_hit": trade.tp1_hit,
                "realized_pnl": trade.realized_pnl,
                "r_multiple": trade.r_multiple,
                "close_reason": trade.close_reason,
                "needs_review": trade.needs_review,
                "signal_entry_reference": trade.signal_entry_reference,
                "swing_high": trade.swing_high,
                "swing_low": trade.swing_low,
                "sweep_high": trade.sweep_high,
                "sweep_low": trade.sweep_low,
                "atr": trade.atr,
                "upper_wick": trade.upper_wick,
                "lower_wick": trade.lower_wick,
                "body": trade.body,
                "wick_body_ratio": trade.wick_body_ratio,
                "close_position": trade.close_position,
                "confirmation_mode": trade.confirmation_mode,
                "sweep_volume_ratio": trade.sweep_volume_ratio,
                "confirmation_volume_ratio": trade.confirmation_volume_ratio,
                "entry_slippage_cost": trade.entry_slippage_cost,
                "mae_r": trade.mae_r,
                "mfe_r": trade.mfe_r,
            }
        )
    return pd.DataFrame(rows, columns=TRADE_LOG_COLUMNS)


def _exit_log(trades: Iterable[Trade]) -> pd.DataFrame:
    rows = []
    for trade in trades:
        for fill in trade.exits:
            rows.append(
                {
                    "trade_id": trade.id,
                    "symbol": trade.symbol,
                    "timestamp": fill.timestamp,
                    "price": fill.price,
                    "qty": fill.qty,
                    "fee": fill.fee,
                    "fee_kind": fill.fee_kind,
                    "slippage_cost": fill.slippage_cost,
                    "reference_price": fill.reference_price,
                    "reason": fill.reason,
                }
            )
    return pd.DataFrame(rows, columns=EXIT_LOG_COLUMNS)


def _summary_markdown(metrics: dict[str, Any]) -> str:
    profit_factor = metrics["profit_factor"]
    profit_factor_text = (
        "inf (no losing trades)" if profit_factor is None else f"{profit_factor:.3f}"
    )
    lines = [
        "# Backtest summary",
        "",
        f"- Period: {metrics.get('start')} -> {metrics.get('end')}",
        f"- Symbols: {', '.join(metrics.get('symbols', []))}",
        f"- Trades: {metrics['trades']}",
        f"- Total return: {metrics['total_return_pct']:.2f}%",
        f"- Win rate: {metrics['win_rate_pct']:.2f}%",
        f"- Profit factor: {profit_factor_text}",
        f"- Expectancy: {metrics['expectancy_r']:.3f} R",
        f"- Max drawdown: {metrics['max_drawdown_pct']:.2f}%",
        f"- Sharpe: {metrics['sharpe_ratio']:.2f}",
        f"- Fees paid: {metrics['total_fees']:.2f} USDT",
        "",
        "> Backtest results are hypotheses, not guarantees. Fees, slippage, funding,",
        "> queue position, and market impact can materially change live performance.",
    ]
    return "\n".join(lines) + "\n"


def _json_safe_number(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_frames(
    data_dir: str | Path,
    symbols: list[str],
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol in symbols:
        frames[symbol] = {
            "15m": load_ohlcv(data_dir, symbol, "15m", start=start, end=end),
            "1h": load_ohlcv(data_dir, symbol, "1h", start=start, end=end),
        }
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backtest the 15m Resistance Sweep & Candle Suppression strategy"
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--symbols", default=None)
    parser.add_argument("--start", default=None, help="ISO datetime (UTC if naive)")
    parser.add_argument("--end", default=None, help="ISO datetime (UTC if naive)")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--initial-equity", type=float, default=None)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download missing data with ccxt before running",
    )
    parser.add_argument("--since", default=None, help="download start date")
    parser.add_argument("--until", default=None, help="download end date")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(trading_mode="backtest")
    except ValidationError as exc:
        print("Configuration error:", file=sys.stderr)
        for error in exc.errors(include_url=False, include_input=False):
            location = ".".join(str(part) for part in error.get("loc", ()))
            print(f"  {location}: {error.get('msg')}", file=sys.stderr)
        return 2
    if args.initial_equity is not None:
        if args.initial_equity <= 0:
            print("--initial-equity must be positive", file=sys.stderr)
            return 2
        settings = settings.model_copy(update={"backtest_initial_equity": args.initial_equity})
    symbols = (
        [item.strip() for item in args.symbols.split(",") if item.strip()]
        if args.symbols
        else settings.symbols
    )
    try:
        start = pd.Timestamp(args.start, tz="UTC").to_pydatetime() if args.start else None
        end = pd.Timestamp(args.end, tz="UTC").to_pydatetime() if args.end else None
    except ValueError as exc:
        print(f"Invalid --start/--end date: {exc}", file=sys.stderr)
        return 2

    if args.fetch:
        if not args.since:
            print("--fetch requires --since", file=sys.stderr)
            return 2
        try:
            since = pd.Timestamp(args.since, tz="UTC").to_pydatetime()
            until = pd.Timestamp(args.until, tz="UTC").to_pydatetime() if args.until else None
        except ValueError as exc:
            print(f"Invalid --since/--until date: {exc}", file=sys.stderr)
            return 2
        print(f"Downloading data for {symbols} ...")
        paths = fetch_and_store(
            data_dir=args.data_dir,
            exchange_id=settings.exchange_id,
            symbols=symbols,
            timeframes=("15m", "1h"),
            since=since,
            until=until,
        )
        for path in paths:
            print(f"  saved {path}")

    try:
        frames = load_frames(args.data_dir, symbols)
    except Exception as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return 2

    engine = Backtester(
        settings=settings,
        frames=frames,
        symbols=symbols,
        start=start,
        end=end,
    )
    result = engine.run()
    run_dir = Path(args.output_dir) / _run_name()
    result.output_dir = run_dir
    result.save()

    report_artifacts = None
    try:
        report_data = build_backtest_report(result, settings)
        report_data.metadata["trigger"] = "backtest_end"
        report_artifacts = generate_report(
            report_data,
            output_dir=settings.resolved_report_dir(),
        )
    except Exception as exc:
        print(f"Report generation warning: {exc}", file=sys.stderr)

    print(json.dumps(result.metrics, indent=2, default=str, allow_nan=False))
    print(f"\nResults saved to {run_dir}")
    if report_artifacts is not None:
        print(f"Report:   {report_artifacts.markdown_path}")
        print(f"JSON:     {report_artifacts.json_path}")
        print()
        print(report_artifacts.digest)
    return 0


def _run_name() -> str:
    return datetime.now(UTC).strftime("backtest_%Y%m%d_%H%M%S_%f")


if __name__ == "__main__":
    raise SystemExit(main())
