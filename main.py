"""Async 15-minute runtime for the short and long liquidity-sweep strategies.

The loop is intentionally boring: sleep until the next 15m boundary, evaluate
only closed candles, reconcile, and let a faster monitor task manage protective
orders.  All position-changing operations run under one asyncio lock so the
candle scanner and monitor cannot race each other.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pandas as pd
from pydantic import ValidationError

from alerts import AlertManager, log_event
from config import Settings, load_settings
from executor import (
    AccountSnapshot,
    BybitExecutor,
    ExecutorError,
    OrderFill,
)
from reporter import build_live_report, generate_report
from risk_manager import (
    DrawdownResult,
    RiskConfig,
    RiskManager,
    estimated_fee,
    round_to_tick,
)
from state_store import (
    BotState,
    ExitFill,
    OrderSnapshot,
    PositionSnapshot,
    StateStore,
    Trade,
    utc_now,
)
from strategy import (
    Signal,
    StrategyParams,
    latest_confirmed_signal,
)


class TradingBot:
    """Live/demo orchestrator."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.alerts = AlertManager(settings)
        self.store = StateStore(settings.resolved_state_file())
        self.state: BotState = BotState()
        self.risk = RiskManager(RiskConfig.from_settings(settings))
        self.params = StrategyParams(**settings.strategy_params())
        self.executor = BybitExecutor(settings, self.alerts)

        self._shutdown = asyncio.Event()
        self._lock = asyncio.Lock()
        self._tasks: list[asyncio.Task[Any]] = []
        self._shutdown_complete = False
        self.dashboard: Any | None = None

    # -------------------------------------------------------------- lifecycle
    async def run(self) -> None:
        if self.settings.trading_mode not in ("demo", "live"):
            raise RuntimeError("main.py only runs demo/live; use backtest.py for backtest mode")
        self._validate_safety()
        await self.alerts.start()
        try:
            self.state = self.store.load()
        except Exception:
            await self.alerts.close()
            raise
        if (
            self.state.open_trades
            and self.state.mode
            and self.state.mode != self.settings.trading_mode
        ):
            await self.alerts.close()
            raise RuntimeError(
                "state file contains open trades from mode "
                f"{self.state.mode!r}, but the configured mode is "
                f"{self.settings.trading_mode!r}; reconcile explicitly before switching"
            )
        self.state.mode = self.settings.trading_mode
        log_event(
            self.alerts.logger,
            "bot_starting",
            "resistance sweep bot starting",
            mode=self.settings.trading_mode,
            symbols=self.settings.symbols,
            state_file=str(self.store.path),
            config=self.settings.safe_summary(),
        )

        try:
            await self.executor.connect()
            await self.executor.prepare_symbols()
            await self._startup_reconcile()
            await self._monitor_once()
            await self._start_dashboard()
            self._install_signal_handlers()
            await self.alerts.notify(
                "startup",
                "bot started and reconciliation complete",
                mode=self.settings.trading_mode,
                effective_execution_mode=self.executor.effective_mode,
                symbols=self.settings.symbols,
                state_file=str(self.store.path),
            )

            # Catch a fresh candle if startup happened just after the boundary.
            await self._scan_once(startup=True)

            scheduler = asyncio.create_task(self._scheduler_loop(), name="candle-scheduler")
            monitor = asyncio.create_task(self._monitor_loop(), name="position-monitor")
            reporter = asyncio.create_task(self._reporting_loop(), name="daily-reporter")
            self._tasks = [scheduler, monitor, reporter]
            await self._shutdown.wait()
        finally:
            await self._graceful_shutdown()

    def _validate_safety(self) -> None:
        if self.settings.trading_mode == "live":
            if not self.settings.confirm_live_trading:
                raise RuntimeError(
                    "live mode requires CONFIRM_LIVE_TRADING=true; refusing to start"
                )
            if not self.settings.api_key or not self.settings.api_secret:
                raise RuntimeError("live mode requires API_KEY and API_SECRET")
        if self.settings.trading_mode == "demo":
            if not self.settings.api_key or not self.settings.api_secret:
                raise RuntimeError("demo mode requires API keys created in Bybit Demo Trading")

    async def _graceful_shutdown(self) -> None:
        if self._shutdown_complete:
            return
        self._shutdown_complete = True
        self._shutdown.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

        try:
            # A cancellation during a post-only entry wait can leave a resting
            # entry order or an untracked fill.  Clean those up first: leave
            # managed positions alone by default, but never leave an unmanaged
            # fill unprotected or a resting entry able to open one after exit.
            try:
                await self.executor.cancel_pending_entry_orders()
                positions = await self.executor.fetch_positions()
                tracked = {
                    trade.symbol for trade in self.state.open_trades.values() if trade.is_open
                }
                untracked = sorted(
                    {
                        position.symbol
                        for position in positions
                        if position.contracts > 0 and position.symbol not in tracked
                    }
                )
                if untracked:
                    await self.alerts.notify(
                        "shutdown_untracked_position",
                        "untracked fill found during shutdown; flattening it",
                        severity="critical",
                        symbols=untracked,
                    )
                    await self.executor.flatten_symbols(untracked)

                # A shutdown can interrupt the few milliseconds between a fill
                # and protective-order placement.  Re-place any missing stop
                # before leaving a managed position open.
                open_orders = await self.executor.fetch_open_orders_all()
                for trade in list(self.state.open_trades.values()):
                    if not trade.is_open:
                        continue
                    live_position = next(
                        (
                            position
                            for position in positions
                            if position.symbol == trade.symbol and position.contracts > 0
                        ),
                        None,
                    )
                    if live_position is None:
                        continue
                    trade.remaining_qty = live_position.contracts
                    try:
                        await self._ensure_stop(trade, open_orders)
                    except Exception as exc:
                        await self.alerts.error(
                            "shutdown_stop_verification_failed",
                            symbol=trade.symbol,
                            trade_id=trade.id,
                            error=str(exc),
                        )
            except Exception as exc:
                log_event(
                    self.alerts.logger,
                    "shutdown_entry_cleanup_failed",
                    "could not verify pending entries during shutdown",
                    level=40,
                    error=str(exc),
                )

            if self.settings.close_positions_on_shutdown:
                async with self._lock:
                    await self._flatten_all("shutdown_close_positions")
                    self.store.save(self.state)
            else:
                self.store.save(self.state)
            await self._generate_report("shutdown")
            await self.alerts.notify(
                "shutdown",
                "bot stopped; open positions and protective orders were left intact"
                if not self.settings.close_positions_on_shutdown
                else "bot stopped; positions were flattened",
            )
        except Exception as exc:
            log_event(
                self.alerts.logger,
                "shutdown_error",
                "error during shutdown",
                level=40,
                error=str(exc),
            )
            try:
                self.store.save(self.state)
            except Exception:
                pass
            try:
                await self._generate_report("shutdown")
            except Exception:
                pass
        finally:
            if self.dashboard is not None:
                try:
                    self.dashboard.stop()
                except Exception:
                    pass
                self.dashboard = None
            await self.executor.close()
            await self.alerts.close()

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._shutdown.set)
            except (NotImplementedError, RuntimeError):
                try:
                    signal.signal(sig, lambda *_: self._shutdown.set())
                except (ValueError, OSError):
                    pass

    # --------------------------------------------------------------- scheduler
    async def _scheduler_loop(self) -> None:
        while not self._shutdown.is_set():
            now = utc_now()
            next_close = next_candle_close(now, self.params.entry_delta)
            target = next_close + timedelta(seconds=self.settings.candle_close_delay_seconds)
            wait_seconds = max(0.0, (target - now).total_seconds())
            try:
                await asyncio.wait_for(self._shutdown.wait(), timeout=wait_seconds)
            except TimeoutError:
                pass
            if self._shutdown.is_set():
                break
            try:
                await self._scan_once(startup=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self.alerts.error(
                    "candle scan failed",
                    error=str(exc),
                    exception_type=type(exc).__name__,
                )

    async def _start_dashboard(self) -> None:
        if not self.settings.dashboard_enabled:
            return
        try:
            from dashboard import start_dashboard

            self.dashboard = start_dashboard(self.settings)
            log_event(
                self.alerts.logger,
                "dashboard_started",
                "local read-only dashboard started",
                url=self.dashboard.url,
                host=self.settings.dashboard_host,
                port=self.settings.dashboard_port,
            )
            await self.alerts.notify(
                "dashboard_started",
                f"dashboard available at {self.dashboard.url}",
                severity="info",
                url=self.dashboard.url,
            )
        except Exception as exc:
            # A dashboard port conflict must never prevent trading.
            log_event(
                self.alerts.logger,
                "dashboard_start_failed",
                "dashboard could not start; bot continues without it",
                level=30,
                error=str(exc),
            )
            await self.alerts.error(
                "dashboard failed to start",
                error=str(exc),
            )

    async def _reporting_loop(self) -> None:
        """Generate a rolling 24h report at 00:00 UTC every day."""

        while not self._shutdown.is_set():
            now = utc_now()
            next_midnight = (now + timedelta(days=1)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            wait_seconds = max(0.0, (next_midnight - now).total_seconds())
            try:
                await asyncio.wait_for(self._shutdown.wait(), timeout=wait_seconds)
            except TimeoutError:
                pass
            if self._shutdown.is_set():
                break
            await self._generate_report("daily", since=utc_now() - timedelta(hours=24))

    async def _generate_report(self, trigger: str, *, since: datetime | None = None) -> None:
        try:
            self.store.save(self.state)
            data = build_live_report(
                self.settings,
                state=self.state,
                mode=self.settings.trading_mode,
                since=since,
            )
            data.metadata["trigger"] = trigger
            artifacts = generate_report(data, output_dir=self.settings.resolved_report_dir())
            self.state.last_report_at = utc_now()
            self.store.save(self.state)
            await self.alerts.report(
                artifacts.digest,
                trigger=trigger,
                markdown_path=str(artifacts.markdown_path),
                json_path=str(artifacts.json_path),
            )
            log_event(
                self.alerts.logger,
                "report_generated",
                "performance report generated",
                trigger=trigger,
                markdown_path=str(artifacts.markdown_path),
                json_path=str(artifacts.json_path),
                net_pnl=artifacts.payload["overall"]["net_pnl"],
                trades=artifacts.payload["overall"]["trades"],
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.alerts.error(
                "report generation failed",
                trigger=trigger,
                error=str(exc),
                exception_type=type(exc).__name__,
            )

    async def _scan_once(self, *, startup: bool) -> None:
        now = utc_now()
        async with self._lock:
            self.state.funnel.cycles += 1
            log_event(
                self.alerts.logger,
                "scan_cycle",
                "15m scan cycle started",
                cycle=self.state.funnel.cycles,
                startup=startup,
                symbols=self.settings.symbols,
            )
            for symbol in self.settings.symbols:
                try:
                    await self._process_symbol_candle(symbol, now, startup=startup)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self.alerts.error(
                        "symbol scan failed",
                        symbol=symbol,
                        error=str(exc),
                        exception_type=type(exc).__name__,
                    )
            self.store.save(self.state)

    async def _process_symbol_candle(self, symbol: str, now: datetime, *, startup: bool) -> None:
        if self._shutdown.is_set():
            return
        df15 = await self.executor.fetch_closed_ohlcv(
            symbol,
            self.settings.entry_timeframe,
            limit=self.settings.ohlcv_limit_15m,
            now=now,
        )
        df1h = await self.executor.fetch_closed_ohlcv(
            symbol,
            self.settings.htf_timeframe,
            limit=self.settings.ohlcv_limit_1h,
            now=now,
        )
        latest_open = _utc(df15.index[-1])
        last_processed = self.store.last_processed(symbol)
        if last_processed is not None and latest_open <= _utc(last_processed):
            return

        sides = tuple(
            side
            for side, enabled in (
                ("short", self.settings.enable_short_strategy),
                ("long", self.settings.enable_long_strategy),
            )
            if enabled
        )
        diagnostics: list[dict[str, object]] = []
        signal = latest_confirmed_signal(
            df15,
            df1h,
            self.params,
            symbol=symbol,
            telemetry=self.state.funnel,
            sides=sides,
            diagnostics_sink=diagnostics,
        )
        detail = diagnostics[-1] if diagnostics else {}
        log_event(
            self.alerts.logger,
            "signal_evaluated",
            "15m confirmation candle evaluated",
            symbol=symbol,
            outcome=detail.get("outcome") or self.state.funnel.last_outcome,
            side=(signal.side if signal else detail.get("side")),
            reason=detail.get("reason"),
            details=detail,
            candle_open=latest_open.isoformat(),
            signal_time=signal.signal_time.isoformat() if signal else None,
        )
        # Persist the processed candle before execution.  A crash can lose one
        # signal but can never cause the same entry to be submitted twice.
        self.state.last_processed_candle[symbol] = latest_open
        self.store.save(self.state)

        if signal is None:
            return
        age = (now - _utc(signal.signal_time)).total_seconds()
        if age > self.settings.max_signal_age_seconds:
            self._block_entry(
                "stale_signal",
                symbol,
                "closed-candle signal is too old to enter safely",
                signal_time=signal.signal_time.isoformat(),
                age_seconds=age,
            )
            return
        if startup:
            log_event(
                self.alerts.logger,
                "startup_signal_found",
                "fresh signal found during startup scan",
                symbol=symbol,
                signal_time=signal.signal_time.isoformat(),
            )

        if self.state.has_symbol(symbol):
            self._block_entry(
                "existing_position",
                symbol,
                "signal ignored because the symbol is already traded",
                signal_time=signal.signal_time.isoformat(),
            )
            return

        snapshot, positions, _unrealized, _realized = await self._refresh_account(now)
        if any(position.symbol == symbol and position.contracts > 0 for position in positions):
            self._block_entry(
                "exchange_position",
                symbol,
                "exchange already has a position in this symbol",
                signal_time=signal.signal_time.isoformat(),
            )
            return
        if await self._evaluate_and_handle_drawdown(snapshot, now):
            self._block_entry(
                "kill_switch",
                symbol,
                "entry blocked by daily drawdown kill-switch",
                signal_time=signal.signal_time.isoformat(),
            )
            return
        if self.state.reconcile_required:
            self._block_entry(
                "reconcile",
                symbol,
                "entry blocked while reconciliation is unresolved",
                signal_time=signal.signal_time.isoformat(),
            )
            return
        if self.state.cooldown_until and now >= _utc(self.state.cooldown_until):
            log_event(
                self.alerts.logger,
                "cooldown_expired",
                "consecutive-loss cooldown expired",
                level=30,
            )
            self.state.cooldown_until = None
            self.store.save(self.state)
        gate = self.risk.evaluate_gates(
            now=now,
            open_positions=self.state.open_trade_count(),
            kill_switch_until=self.state.kill_switch_until,
            cooldown_until=self.state.cooldown_until,
            reconcile_required=self.state.reconcile_required,
        )
        if not gate.allowed:
            block_reason = _gate_block_reason(gate.reason)
            self._block_entry(
                block_reason,
                symbol,
                "entry blocked by risk gate",
                gate_reason=gate.reason,
                signal_time=signal.signal_time.isoformat(),
            )
            return
        if self._shutdown.is_set():
            return
        await self._execute_signal(signal, snapshot, now)

    # --------------------------------------------------------------- execution
    async def _execute_signal(
        self, signal: Signal, account: AccountSnapshot, now: datetime
    ) -> None:
        symbol = signal.symbol
        constraints = self.executor.constraints[symbol]
        ticker = await self.executor.fetch_ticker_price(symbol)
        intended = signal.entry_reference
        side = signal.side

        # Shorts sell just below the close and wait for a pullback; longs buy
        # just above the close and wait for a rally. Both remain post-only.
        offset = self.settings.entry_limit_offset_pct
        if side == "short":
            raw_limit = intended * (1.0 - offset)
            limit_price = round_to_tick(raw_limit, constraints.price_step, rounding="down")
        else:
            raw_limit = intended * (1.0 + offset)
            limit_price = round_to_tick(raw_limit, constraints.price_step, rounding="up")
        if limit_price <= 0:
            await self.alerts.notify(
                "entry_skipped_price",
                "could not construct a valid post-only entry price",
                severity="warning",
                symbol=symbol,
                side=side,
                ticker=ticker,
                limit_price=limit_price,
            )
            return

        stop_price = self.executor.normalize_stop(symbol, signal.stop_price, side)
        stop_ok = stop_price > limit_price if side == "short" else stop_price < limit_price
        if not stop_ok:
            await self.alerts.notify(
                "entry_skipped_stop",
                f"structural stop is not on the correct side of the planned {side} entry",
                severity="warning",
                symbol=symbol,
                side=side,
                stop_price=stop_price,
                limit_price=limit_price,
            )
            return

        sizing = self.risk.size_position(
            equity_usdt=account.available,
            entry_price=limit_price,
            stop_price=stop_price,
            constraints=constraints,
            side=side,
        )
        if not sizing.accepted:
            self._block_entry(
                "sizing",
                symbol,
                "position sizing rejected",
                reason=sizing.reason,
                equity=account.available,
                limit_price=limit_price,
                stop_price=stop_price,
            )
            return
        for warning in sizing.warnings:
            await self.alerts.notify(
                "risk_warning",
                warning,
                severity="warning",
                symbol=symbol,
                qty=sizing.qty,
                notional=sizing.notional,
                risk_amount=sizing.risk_amount,
                side=side,
            )

        try:
            self.risk.build_exit_plan(
                qty=sizing.qty,
                entry_price=limit_price,
                stop_price=stop_price,
                constraints=constraints,
                side=side,
            )
        except Exception as exc:
            self._block_entry(
                "sizing",
                symbol,
                "calculated stop/target geometry is invalid; entry skipped",
                error=str(exc),
                limit_price=limit_price,
                stop_price=stop_price,
            )
            return

        log_event(
            self.alerts.logger,
            "entry_submitting",
            f"submitting post-only {side} entry",
            symbol=symbol,
            side=side,
            qty=sizing.qty,
            limit_price=limit_price,
            stop_price=stop_price,
            intended_price=intended,
            risk_amount=sizing.risk_amount,
            risk_pct=sizing.risk_pct,
            signal_time=signal.signal_time.isoformat(),
        )
        fill = await self.executor.create_post_only_entry(
            symbol=symbol,
            qty=sizing.qty,
            intended_price=intended,
            limit_price=limit_price,
            side=side,
        )
        if fill.limit_timed_out:
            self.state.funnel.record_limit_timeout(symbol=symbol)
            log_event(
                self.alerts.logger,
                "limit_timeout",
                "post-only entry timed out",
                symbol=symbol,
                intended_price=intended,
                limit_price=limit_price,
                fallback_used=fill.used_market,
                filled=fill.filled_qty,
            )
        if not fill.filled:
            self.state.funnel.record_entry_not_filled(symbol=symbol)
            await self.alerts.notify(
                "entry_not_filled",
                "entry order produced no fill; no position was opened",
                severity="warning",
                symbol=symbol,
                intended_price=intended,
                limit_price=limit_price,
                limit_timed_out=fill.limit_timed_out,
            )
            self.store.save(self.state)
            return

        try:
            plan = self.risk.build_exit_plan(
                qty=fill.filled_qty,
                entry_price=fill.average_price,
                stop_price=stop_price,
                constraints=constraints,
                side=side,
            )
        except Exception as exc:
            await self.alerts.notify(
                "entry_plan_failed",
                "entry filled but exit plan is invalid; flattening immediately",
                severity="critical",
                symbol=symbol,
                error=str(exc),
                filled=fill.filled_qty,
                average=fill.average_price,
            )
            await self.executor.market_close(symbol, fill.filled_qty)
            return

        fee_rate = (
            self.settings.backtest_taker_fee
            if fill.used_market
            else self.settings.backtest_maker_fee
        )
        entry_fee = fill.fee or estimated_fee(
            price=fill.average_price, qty=fill.filled_qty, rate=fee_rate
        )
        trade = Trade(
            id=make_trade_id(),
            symbol=symbol,
            side=side,
            mode=self.settings.trading_mode,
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
            entry_order_ids=list(fill.order_ids),
            entry_order_id=fill.order_ids[-1] if fill.order_ids else "",
            entry_price=fill.average_price,
            entry_fee=entry_fee,
            entry_was_maker=not fill.used_market,
            entry_slippage_cost=max(
                0.0,
                (
                    (signal.entry_reference - fill.average_price)
                    if side == "short"
                    else (fill.average_price - signal.entry_reference)
                )
                * plan.qty,
            ),
            qty=plan.qty,
            remaining_qty=plan.qty,
            initial_stop=stop_price,
            stop_price=stop_price,
            tp1_price=plan.tp1_price,
            tp2_price=plan.tp2_price,
            tp1_qty=plan.tp1_qty,
            tp2_qty=plan.tp2_qty,
            breakeven_price=plan.breakeven_price,
            stop_distance=plan.stop_distance,
        )
        self.state.funnel.record_entry(used_market=fill.used_market, symbol=symbol)
        self.state.open_trades[trade.id] = trade
        try:
            self.store.save(self.state)
        except Exception as exc:
            await self.alerts.notify(
                "state_write_failed_after_fill",
                "could not persist the new trade; flattening the unprotected position",
                severity="critical",
                symbol=symbol,
                trade_id=trade.id,
                error=str(exc),
            )
            self.state.open_trades.pop(trade.id, None)
            try:
                await self.executor.market_close(symbol, trade.remaining_qty)
            except Exception as close_exc:
                await self.alerts.notify(
                    "state_write_emergency_close_failed",
                    "position may be open and unprotected after a state write failure",
                    severity="critical",
                    symbol=symbol,
                    error=str(close_exc),
                )
            raise

        log_event(
            self.alerts.logger,
            "entry_executed",
            f"{side} entry filled",
            symbol=symbol,
            side=side,
            trade_id=trade.id,
            qty=trade.qty,
            entry_price=trade.entry_price,
            stop_price=trade.stop_price,
            used_market=fill.used_market,
            limit_timed_out=fill.limit_timed_out,
        )
        try:
            stop_order = await self.executor.place_stop_loss(
                symbol=symbol,
                qty=trade.remaining_qty,
                stop_price=trade.stop_price,
                side=side,
            )
            trade.sl_order_id = str(stop_order.get("id") or "")
            if not trade.sl_order_id:
                raise ExecutorError("stop order returned no id")
        except Exception as exc:
            await self.alerts.notify(
                "protective_stop_failed",
                "entry filled but stop could not be placed; flattening now",
                severity="critical",
                symbol=symbol,
                trade_id=trade.id,
                error=str(exc),
            )
            await self._emergency_close(trade, now, "protective_stop_failed")
            return

        self.store.save(self.state)
        tp_errors: list[str] = []
        try:
            tp1 = await self.executor.place_take_profit(
                symbol=symbol,
                qty=trade.tp1_qty,
                price=trade.tp1_price,
                side=side,
            )
            trade.tp1_order_id = str(tp1.get("id") or "")
        except Exception as exc:
            tp_errors.append(f"TP1: {exc}")
        try:
            tp2 = await self.executor.place_take_profit(
                symbol=symbol,
                qty=trade.tp2_qty,
                price=trade.tp2_price,
                side=side,
            )
            trade.tp2_order_id = str(tp2.get("id") or "")
        except Exception as exc:
            tp_errors.append(f"TP2: {exc}")
        if tp_errors:
            trade.notes.extend(tp_errors)
            await self.alerts.notify(
                "tp_orders_incomplete",
                "one or more take-profit orders failed; monitor will retry",
                severity="warning",
                symbol=symbol,
                trade_id=trade.id,
                errors=tp_errors,
            )
        self.store.save(self.state)
        await self.alerts.entry(
            symbol=symbol,
            side=side,
            trade_id=trade.id,
            qty=trade.qty,
            entry_price=trade.entry_price,
            stop_price=trade.stop_price,
            tp1_price=trade.tp1_price,
            tp2_price=trade.tp2_price,
            risk_amount=plan.risk_amount,
            used_market=fill.used_market,
            mode=self.settings.trading_mode,
        )

    def _block_entry(
        self,
        reason: str,
        symbol: str,
        message: str,
        **data: Any,
    ) -> None:
        self.state.funnel.record_block(reason, symbol=symbol)
        log_event(
            self.alerts.logger,
            "entry_blocked",
            message,
            level=30,
            symbol=symbol,
            reason=reason,
            **data,
        )

    # ---------------------------------------------------------------- monitor
    async def _monitor_loop(self) -> None:
        while not self._shutdown.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown.wait(),
                    timeout=self.settings.monitor_interval_seconds,
                )
                break
            except TimeoutError:
                pass
            try:
                await self._monitor_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self.alerts.error(
                    "position monitor cycle failed",
                    error=str(exc),
                    exception_type=type(exc).__name__,
                )

    async def _monitor_once(self) -> None:
        async with self._lock:
            now = utc_now()
            self.state.last_heartbeat = now
            if self.state.cooldown_until and now >= _utc(self.state.cooldown_until):
                log_event(
                    self.alerts.logger,
                    "cooldown_expired",
                    "consecutive-loss cooldown expired",
                    level=30,
                )
                self.state.cooldown_until = None
            snapshot, positions, _unrealized, _realized = await self._refresh_account(now)
            await self._evaluate_and_handle_drawdown(snapshot, now)

            # Recover any unmanaged position that appeared outside the bot.  The
            # configured policy is deliberately explicit.
            tracked = {trade.symbol for trade in self.state.open_trades.values() if trade.is_open}
            orphan_symbols = [
                position.symbol
                for position in positions
                if position.symbol not in tracked and position.contracts > 0
            ]
            if orphan_symbols:
                await self.alerts.notify(
                    "orphan_position_detected",
                    "exchange position has no tracked bot trade",
                    severity="critical",
                    symbols=orphan_symbols,
                    policy=self.settings.reconcile_orphan_policy,
                )
                if self.settings.reconcile_orphan_policy == "flatten":
                    await self.executor.flatten_symbols(sorted(set(orphan_symbols)))
                else:
                    self.state.reconcile_required = True
                    self.state.reconcile_notes.append(
                        f"orphan position(s) at {now.isoformat()}: {orphan_symbols}"
                    )

            open_orders = await self.executor.fetch_open_orders_all()
            positions_by_symbol = {
                position.symbol: position for position in positions if position.contracts > 0
            }
            for trade in list(self.state.open_trades.values()):
                if trade.status != "open":
                    continue
                try:
                    await self._sync_trade(
                        trade, positions_by_symbol.get(trade.symbol), open_orders, now
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self.alerts.error(
                        "trade_sync_failed",
                        symbol=trade.symbol,
                        trade_id=trade.id,
                        error=str(exc),
                    )
            self.store.save(self.state)

    async def _sync_trade(
        self,
        trade: Trade,
        position: PositionSnapshot | None,
        open_orders: list[OrderSnapshot],
        now: datetime,
    ) -> None:
        if trade.status != "open":
            return
        fills: dict[str, Any] = {}
        for order_id in _trade_order_ids(trade):
            fill = await self.executor.fetch_order_fill(order_id, trade.symbol)
            if fill is not None:
                fills[order_id] = fill

        if position is None or position.contracts <= 0:
            await self._handle_flat_trade(trade, fills, now)
            return

        if position.side and position.side.lower() != trade.side:
            trade.needs_review = True
            trade.notes.append(
                f"exchange position side {position.side!r} does not match trade side "
                f"{trade.side!r} at {now.isoformat()}"
            )
            await self.alerts.notify(
                "position_side_mismatch",
                "exchange position side does not match the tracked trade",
                severity="critical",
                symbol=trade.symbol,
                trade_id=trade.id,
                expected_side=trade.side,
                exchange_side=position.side,
            )
        if position.mark_price > 0:
            trade.last_mark_price = position.mark_price
            trade.observe_price(position.mark_price)
        trade.unrealized_pnl = position.unrealized_pnl
        trade.last_update_at = now
        if abs(position.contracts - trade.remaining_qty) > 1e-9:
            trade.remaining_qty = position.contracts
            trade.notes.append(
                f"position quantity reconciled to {position.contracts:.10g} at {now.isoformat()}"
            )

        if not trade.tp1_hit and trade.tp1_order_id:
            tp1_fill = fills.get(trade.tp1_order_id)
            if tp1_fill and tp1_fill.filled > 0 and _is_filled(tp1_fill.status):
                await self._apply_tp1(trade, tp1_fill, position.contracts, now)
                return

        await self._ensure_stop(trade, open_orders)
        if trade.status != "open":
            return
        await self._ensure_tp(trade, open_orders, is_tp1=True)
        await self._ensure_tp(trade, open_orders, is_tp1=False)

    async def _handle_flat_trade(self, trade: Trade, fills: dict[str, Any], now: datetime) -> None:
        # Record a TP1 fill that completed just before the final close.
        if not trade.tp1_hit and trade.tp1_order_id:
            tp1_fill = fills.get(trade.tp1_order_id)
            if tp1_fill and tp1_fill.filled > 0:
                price = tp1_fill.average or trade.tp1_price
                qty = min(tp1_fill.filled, trade.tp1_qty)
                fee = tp1_fill.fee or estimated_fee(
                    price=price,
                    qty=qty,
                    rate=self.settings.backtest_maker_fee,
                )
                self._record_exit(
                    trade,
                    price=price,
                    qty=qty,
                    fee=fee,
                    reason="tp1",
                    timestamp=now,
                    fee_kind=_resolved_fee_kind(tp1_fill, "maker"),
                    reference_price=trade.tp1_price,
                )
                trade.tp1_hit = True

        final: OrderFill | None = None
        reason = "reconciled_flat"
        if trade.tp2_order_id:
            candidate = fills.get(trade.tp2_order_id)
            if candidate and candidate.filled > 0 and _is_filled(candidate.status):
                final = candidate
                reason = "take_profit_2"
        if final is None and trade.be_stop_order_id:
            candidate = fills.get(trade.be_stop_order_id)
            if candidate and candidate.filled > 0 and _is_filled(candidate.status):
                final = candidate
                reason = "breakeven_stop"
        if final is None and trade.sl_order_id:
            candidate = fills.get(trade.sl_order_id)
            if candidate and candidate.filled > 0 and _is_filled(candidate.status):
                final = candidate
                reason = "stop_loss"

        if final is not None and final.average:
            price = final.average
            final_fee_rate = (
                self.settings.backtest_maker_fee
                if reason == "take_profit_2"
                else self.settings.backtest_taker_fee
            )
            fee = final.fee or estimated_fee(
                price=price,
                qty=trade.remaining_qty,
                rate=final_fee_rate,
            )
            needs_review = False
        else:
            # Reconciliation must not invent a fill price.  Use the current mark
            # only to keep accounting consistent and flag the trade for review.
            try:
                price = await self.executor.fetch_ticker_price(trade.symbol)
            except Exception:
                price = trade.entry_price
            fee = estimated_fee(
                price=price,
                qty=trade.remaining_qty,
                rate=self.settings.backtest_taker_fee,
            )
            needs_review = True

        if trade.remaining_qty > 0:
            reference_price = {
                "take_profit_2": trade.tp2_price,
                "breakeven_stop": trade.breakeven_price,
                "stop_loss": trade.stop_price,
            }.get(reason)
            self._record_exit(
                trade,
                price=price,
                qty=trade.remaining_qty,
                fee=fee,
                reason=reason,
                timestamp=now,
                fee_kind=(_resolved_fee_kind(final, "maker") if final is not None else "maker")
                if reason == "take_profit_2"
                else "taker",
                reference_price=reference_price,
            )
        await self._finalize_trade(
            trade,
            reason=reason,
            now=now,
            needs_review=needs_review or trade.needs_review,
        )

    async def _apply_tp1(
        self,
        trade: Trade,
        fill: OrderFill,
        position_qty: float,
        now: datetime,
    ) -> None:
        if trade.tp1_hit:
            return
        price = fill.average or trade.tp1_price
        qty = fill.filled or trade.tp1_qty
        qty = min(qty, trade.remaining_qty)
        fee = fill.fee or estimated_fee(price=price, qty=qty, rate=self.settings.backtest_maker_fee)
        self._record_exit(
            trade,
            price=price,
            qty=qty,
            fee=fee,
            reason="tp1",
            timestamp=now,
            fee_kind=_resolved_fee_kind(fill, "maker"),
            reference_price=trade.tp1_price,
        )
        trade.tp1_hit = True
        trade.remaining_qty = max(position_qty, 0.0)
        if trade.remaining_qty <= 0:
            # The final TP likely filled inside the same polling interval.  Let
            # the next flat-position sync record the exact final fill rather than
            # inventing a TP2 price here.
            self.store.save(self.state)
            return

        await self.executor.cancel_order_safe(trade.sl_order_id, trade.symbol)
        trade.sl_order_id = None
        self.store.save(self.state)
        try:
            be_order = await self.executor.place_stop_loss(
                symbol=trade.symbol,
                qty=trade.remaining_qty,
                stop_price=trade.breakeven_price,
                side=trade.side,
            )
            trade.be_stop_order_id = str(be_order.get("id") or "")
            if not trade.be_stop_order_id:
                raise ExecutorError("breakeven stop returned no id")
        except Exception as exc:
            await self.alerts.notify(
                "breakeven_stop_failed",
                "TP1 filled but breakeven stop failed; flattening remainder",
                severity="critical",
                symbol=trade.symbol,
                trade_id=trade.id,
                error=str(exc),
            )
            await self._emergency_close(trade, now, "breakeven_stop_failed")
            return
        self.store.save(self.state)
        await self.alerts.tp1(
            symbol=trade.symbol,
            side=trade.side,
            trade_id=trade.id,
            price=price,
            qty=qty,
            remaining_qty=trade.remaining_qty,
            breakeven_stop=trade.breakeven_price,
        )

    async def _ensure_stop(self, trade: Trade, open_orders: list[OrderSnapshot]) -> None:
        expected = trade.breakeven_price if trade.tp1_hit else trade.stop_price
        expected_id = trade.be_stop_order_id if trade.tp1_hit else trade.sl_order_id
        candidate = _find_open_stop(
            open_orders, trade.symbol, expected, expected_id, side=trade.side
        )
        if candidate is not None:
            if trade.tp1_hit:
                trade.be_stop_order_id = candidate.id
                # A pre-TP1 structural stop must never coexist with the BE stop.
                if trade.sl_order_id and trade.sl_order_id != candidate.id:
                    await self.executor.cancel_order_safe(trade.sl_order_id, trade.symbol)
                    trade.sl_order_id = None
            else:
                trade.sl_order_id = candidate.id
            return

        # The local open-order snapshot can lag a just-created order.  Verify by
        # id before concluding a protective stop is missing.
        if expected_id:
            current = await self.executor.fetch_order_fill(expected_id, trade.symbol)
            if current is not None and _is_open_status(current.status):
                return
            await self.executor.cancel_order_safe(expected_id, trade.symbol)
        stale_ids = {
            order_id
            for order_id in (
                trade.sl_order_id if trade.tp1_hit else None,
                trade.be_stop_order_id if not trade.tp1_hit else None,
            )
            if order_id
        }
        for stale_id in stale_ids:
            await self.executor.cancel_order_safe(stale_id, trade.symbol)

        try:
            stop_order = await self.executor.place_stop_loss(
                symbol=trade.symbol,
                qty=trade.remaining_qty,
                stop_price=expected,
                side=trade.side,
            )
            order_id = str(stop_order.get("id") or "")
            if not order_id:
                raise ExecutorError("replacement stop returned no id")
            if trade.tp1_hit:
                trade.be_stop_order_id = order_id
            else:
                trade.sl_order_id = order_id
            self.store.save(self.state)
            await self.alerts.notify(
                "stop_replaced",
                "protective stop was re-placed during reconciliation",
                severity="warning",
                symbol=trade.symbol,
                trade_id=trade.id,
                stop_price=expected,
                order_id=order_id,
            )
        except Exception as exc:
            await self.alerts.notify(
                "stop_replacement_failed",
                "could not re-place protective stop; flattening position",
                severity="critical",
                symbol=trade.symbol,
                trade_id=trade.id,
                error=str(exc),
            )
            await self._emergency_close(trade, utc_now(), "stop_replacement_failed")

    async def _ensure_tp(
        self, trade: Trade, open_orders: list[OrderSnapshot], *, is_tp1: bool
    ) -> None:
        if is_tp1 and trade.tp1_hit:
            return
        price = trade.tp1_price if is_tp1 else trade.tp2_price
        qty = trade.tp1_qty if is_tp1 else min(trade.tp2_qty, trade.remaining_qty)
        order_id = trade.tp1_order_id if is_tp1 else trade.tp2_order_id
        if qty <= 0:
            return
        existing = _find_open_limit_exit(
            open_orders, trade.symbol, price, order_id, side=trade.side
        )
        if existing is not None:
            if is_tp1:
                trade.tp1_order_id = existing.id
            else:
                trade.tp2_order_id = existing.id
            return
        if order_id:
            current = await self.executor.fetch_order_fill(order_id, trade.symbol)
            if current is not None and _is_open_status(current.status):
                return
        try:
            order = await self.executor.place_take_profit(
                symbol=trade.symbol, qty=qty, price=price, side=trade.side
            )
            new_id = str(order.get("id") or "")
            if is_tp1:
                trade.tp1_order_id = new_id
            else:
                trade.tp2_order_id = new_id
            self.store.save(self.state)
        except Exception as exc:
            await self.alerts.notify(
                "tp_replace_failed",
                "take-profit order could not be re-placed; will retry",
                severity="warning",
                symbol=trade.symbol,
                trade_id=trade.id,
                is_tp1=is_tp1,
                error=str(exc),
            )

    async def _finalize_trade(
        self,
        trade: Trade,
        *,
        reason: str,
        now: datetime,
        needs_review: bool = False,
    ) -> None:
        if trade.status == "closed":
            return
        await self._cancel_trade_orders(trade)
        trade.status = "closed"
        trade.close_reason = reason
        trade.closed_at = now
        trade.needs_review = bool(needs_review or trade.needs_review)
        trade.remaining_qty = 0.0
        trade.unrealized_pnl = 0.0
        trade.last_update_at = now
        self.state.open_trades.pop(trade.id, None)
        if not any(existing.id == trade.id for existing in self.state.closed_trades):
            self.state.closed_trades.append(trade)

        is_stop_out_loss = bool(
            reason == "stop_loss" and not trade.tp1_hit and trade.realized_pnl < 0
        )
        update = self.risk.on_trade_closed(
            now=now,
            previous_consecutive_losses=self.state.consecutive_losses,
            is_stop_out_loss=is_stop_out_loss,
        )
        self.state.consecutive_losses = update.consecutive_losses
        if update.cooldown_until is not None:
            self.state.cooldown_until = update.cooldown_until
        self.store.save(self.state)

        data = {
            "symbol": trade.symbol,
            "side": trade.side,
            "trade_id": trade.id,
            "reason": reason,
            "entry_price": trade.entry_price,
            "realized_pnl": trade.realized_pnl,
            "r_multiple": trade.r_multiple,
            "consecutive_losses": self.state.consecutive_losses,
            "needs_review": trade.needs_review,
        }
        if reason == "stop_loss":
            await self.alerts.stop_out(**data)
        elif reason == "take_profit_2":
            await self.alerts.tp2(**data)
        elif reason == "breakeven_stop":
            await self.alerts.notify("breakeven_stop", "breakeven stop filled after TP1", **data)
        elif reason == "daily_kill_switch":
            await self.alerts.notify(
                "position_closed",
                "position closed by daily drawdown kill-switch",
                severity="warning",
                **data,
            )
        else:
            await self.alerts.notify("trade_closed", "trade closed", severity="warning", **data)

        if update.cooldown_triggered:
            await self.alerts.notify(
                "loss_cooldown",
                "consecutive stop-out limit reached; new entries paused",
                severity="critical",
                consecutive_losses=self.state.consecutive_losses,
                cooldown_until=self.state.cooldown_until.isoformat()
                if self.state.cooldown_until
                else None,
                cooldown_hours=self.settings.loss_cooldown_hours,
            )

    async def _emergency_close(self, trade: Trade, now: datetime, reason: str) -> None:
        try:
            reference_price = await self.executor.fetch_ticker_price(trade.symbol)
        except Exception:
            reference_price = None
        try:
            fill = await self.executor.market_close(trade.symbol, trade.remaining_qty)
        except Exception as exc:
            trade.needs_review = True
            trade.notes.append(f"emergency close failed: {exc}")
            self.store.save(self.state)
            await self.alerts.notify(
                "emergency_close_failed",
                "EMERGENCY CLOSE FAILED; position may be unprotected",
                severity="critical",
                symbol=trade.symbol,
                trade_id=trade.id,
                error=str(exc),
            )
            return
        if fill is not None and fill.average:
            price = fill.average
            fee = fill.fee or estimated_fee(
                price=price,
                qty=trade.remaining_qty,
                rate=self.settings.backtest_taker_fee,
            )
            if trade.remaining_qty > 0:
                self._record_exit(
                    trade,
                    price=price,
                    qty=trade.remaining_qty,
                    fee=fee,
                    reason=reason,
                    timestamp=now,
                    fee_kind="taker",
                    reference_price=reference_price,
                )
        else:
            trade.needs_review = True
        await self._finalize_trade(trade, reason=reason, now=now, needs_review=trade.needs_review)

    async def _cancel_trade_orders(self, trade: Trade) -> None:
        for order_id in _trade_order_ids(trade):
            await self.executor.cancel_order_safe(order_id, trade.symbol)

    def _record_exit(
        self,
        trade: Trade,
        *,
        price: float,
        qty: float,
        fee: float,
        reason: str,
        timestamp: datetime,
        fee_kind: Literal["maker", "taker", "unknown"],
        reference_price: float | None = None,
    ) -> None:
        slippage_cost = 0.0
        if reference_price is not None and reference_price > 0:
            adverse = price - reference_price if trade.side == "short" else reference_price - price
            slippage_cost = max(0.0, adverse * qty)
        trade.observe_price(price)
        trade.add_exit(
            ExitFill(
                price=price,
                qty=qty,
                fee=fee,
                reason=reason,
                timestamp=timestamp,
                fee_kind=fee_kind,
                slippage_cost=slippage_cost,
                reference_price=reference_price,
            )
        )

    # --------------------------------------------------------------- risk
    async def _refresh_account(
        self, now: datetime
    ) -> tuple[AccountSnapshot, list[PositionSnapshot], float, float]:
        snapshot = await self.executor.account_snapshot()
        positions = await self.executor.fetch_positions()
        unrealized = sum(position.unrealized_pnl for position in positions)
        window_start = now - timedelta(hours=24)
        realized = sum(
            trade.realized_pnl
            for trade in self.state.closed_trades
            if trade.closed_at
            and _utc(trade.closed_at) >= window_start
            and trade.status == "closed"
        )
        self.state.last_available = snapshot.available
        self.state.last_unrealized_pnl = unrealized
        self.state.last_realized_pnl = realized
        self.store.append_equity(
            equity=snapshot.equity,
            now=now,
            realized_pnl=realized,
            unrealized_pnl=unrealized,
            sample_seconds=self.settings.equity_sample_seconds,
        )
        return snapshot, positions, unrealized, realized

    async def _evaluate_and_handle_drawdown(self, snapshot: AccountSnapshot, now: datetime) -> bool:
        if self.state.kill_switch_until:
            until = _utc(self.state.kill_switch_until)
            if now < until:
                # A crash during the original flatten must not leave the account
                # holding a position through a 24-hour halt.
                if self.settings.daily_drawdown_close_positions and self.state.open_trades:
                    await self._flatten_all("daily_kill_switch_recovery")
                return True
            log_event(
                self.alerts.logger,
                "kill_switch_expired",
                "24-hour drawdown halt expired; re-baselining equity window",
                level=30,
                until=until.isoformat(),
            )
            self.state.kill_switch_until = None
            self.state.equity_history = []
            self.store.append_equity(equity=snapshot.equity, now=now, sample_seconds=0)

        history = [(_utc(point.timestamp), point.equity) for point in self.state.equity_history]
        result = self.risk.evaluate_daily_drawdown(
            equity_now=snapshot.equity,
            equity_history=history,
            now=now,
        )
        if not result.triggered:
            return False
        await self._trigger_kill_switch(result, now)
        return True

    async def _trigger_kill_switch(self, drawdown: DrawdownResult, now: datetime) -> None:
        until = self.risk.kill_switch_until(now)
        if self.state.kill_switch_until and now < _utc(self.state.kill_switch_until):
            return
        self.state.kill_switch_until = until
        self.store.save(self.state)
        await self.alerts.kill_switch(
            drawdown_pct=drawdown.drawdown_pct,
            peak_equity=drawdown.peak_equity,
            current_equity=drawdown.current_equity,
            window_start=drawdown.window_start.isoformat(),
            halt_until=until.isoformat(),
            close_positions=self.settings.daily_drawdown_close_positions,
        )
        # Always remove resting entry orders.  Protective stops/TPs stay in
        # place unless the configured policy also flattens positions.
        try:
            await self.executor.cancel_pending_entry_orders()
        except Exception as exc:
            await self.alerts.error(
                "could not cancel pending entry orders during kill-switch",
                error=str(exc),
            )
        try:
            if self.settings.daily_drawdown_close_positions:
                await self._flatten_all("daily_kill_switch")
        finally:
            # A reporting failure must not suppress the kill-switch itself, and
            # a flatten network failure must not suppress the report.
            await self._generate_report("kill_switch")

    async def _flatten_all(self, reason: str) -> None:
        open_symbols = {trade.symbol for trade in self.state.open_trades.values()}
        live_positions = await self.executor.fetch_positions()
        reference_by_symbol = {
            position.symbol: position.mark_price
            for position in live_positions
            if position.contracts > 0 and position.mark_price > 0
        }
        position_symbols = {
            position.symbol for position in live_positions if position.contracts > 0
        }
        symbols = sorted(open_symbols | position_symbols)
        if not symbols:
            return
        try:
            results = await self.executor.flatten_symbols(symbols)
        except Exception as exc:
            await self.alerts.notify(
                "flatten_all_failed",
                "could not flatten all positions",
                severity="critical",
                symbols=symbols,
                error=str(exc),
            )
            return

        # Never mark a trade closed just because a flatten request was sent.
        # Confirm the exchange position is actually flat first.
        live_after = await self.executor.fetch_positions()
        still_open = {
            position.symbol
            for position in live_after
            if position.contracts > 0 and position.symbol in symbols
        }
        for trade in list(self.state.open_trades.values()):
            if trade.status != "open":
                continue
            if trade.symbol in still_open:
                trade.needs_review = True
                live_position = next(
                    (
                        position
                        for position in live_after
                        if position.symbol == trade.symbol and position.contracts > 0
                    ),
                    None,
                )
                if live_position is not None:
                    trade.remaining_qty = live_position.contracts
                trade.notes.append(
                    f"flatten failed at {utc_now().isoformat()}; position remains open"
                )
                await self.alerts.notify(
                    "flatten_incomplete",
                    "position is still open after a flatten attempt; leaving state open",
                    severity="critical",
                    symbol=trade.symbol,
                    trade_id=trade.id,
                )
                try:
                    # flatten_symbols() cancels bot orders before closing.  If
                    # closing failed, restore protection immediately.
                    orders = await self.executor.fetch_open_orders(trade.symbol)
                    await self._ensure_stop(trade, orders)
                except Exception as exc:
                    await self.alerts.error(
                        "could not restore stop after failed flatten",
                        symbol=trade.symbol,
                        error=str(exc),
                    )
                continue
            result = results.get(trade.symbol) or {}
            average = result.get("average")
            if not average:
                try:
                    average = await self.executor.fetch_ticker_price(trade.symbol)
                except Exception:
                    average = trade.entry_price
                trade.needs_review = True
            if trade.remaining_qty > 0:
                self._record_exit(
                    trade,
                    price=float(average),
                    qty=trade.remaining_qty,
                    fee=estimated_fee(
                        price=float(average),
                        qty=trade.remaining_qty,
                        rate=self.settings.backtest_taker_fee,
                    ),
                    reason=reason,
                    timestamp=utc_now(),
                    fee_kind="taker",
                    reference_price=reference_by_symbol.get(trade.symbol),
                )
            await self._finalize_trade(
                trade, reason=reason, now=utc_now(), needs_review=trade.needs_review
            )
        self.store.save(self.state)

    # -------------------------------------------------------------- reconcile
    async def _startup_reconcile(self) -> None:
        async with self._lock:
            positions = await self.executor.fetch_positions()
            open_orders = await self.executor.fetch_open_orders_all()
            known = {order.id: order for order in open_orders}
            for trade in self.state.open_trades.values():
                for snapshot in await self.executor.fetch_snapshots_for_trade(
                    _trade_order_ids(trade), trade.symbol
                ):
                    known[snapshot.id] = snapshot

            report = self.store.reconcile(
                positions=positions,
                orders=list(known.values()),
                now=utc_now(),
            )
            log_event(
                self.alerts.logger,
                "startup_reconciliation",
                "startup reconciliation completed",
                report=report.summary(),
            )

            symbol_by_order = {order.id: order.symbol for order in known.values()}
            for order_id in report.duplicate_stop_orders:
                await self.executor.cancel_order_safe(order_id, symbol_by_order.get(order_id, ""))
            orphan_symbols = {position.symbol for position in report.orphan_positions}
            for order_id in report.unknown_bot_orders:
                symbol = symbol_by_order.get(order_id, "")
                order = known.get(order_id)
                if (
                    symbol in orphan_symbols
                    and self.settings.reconcile_orphan_policy == "halt"
                    and order is not None
                    and order.reduce_only
                ):
                    # Preserve protective orders on an orphan position while
                    # the operator investigates the halt.  Untracked entries are
                    # still canceled.
                    continue
                await self.executor.cancel_order_safe(order_id, symbol)

            # Re-check missing stops against a fresh order list before placing.
            if report.missing_stops:
                refreshed = await self.executor.fetch_open_orders_all()
                for trade_id in report.missing_stops:
                    trade = self.state.open_trades.get(trade_id)
                    if trade is not None:
                        await self._ensure_stop(trade, refreshed)

            if report.orphan_positions:
                symbols = sorted({position.symbol for position in report.orphan_positions})
                if self.settings.reconcile_orphan_policy == "flatten":
                    await self.executor.flatten_symbols(symbols)
                    remaining = await self.executor.fetch_positions()
                    remaining_symbols = {
                        position.symbol
                        for position in remaining
                        if position.contracts > 0 and position.symbol in symbols
                    }
                    self.state.reconcile_required = bool(remaining_symbols)
                    if remaining_symbols:
                        await self.alerts.notify(
                            "orphan_flatten_incomplete",
                            "orphan position remained after flatten attempt",
                            severity="critical",
                            symbols=sorted(remaining_symbols),
                        )
                else:
                    self.state.reconcile_required = True
                    await self.alerts.notify(
                        "orphan_position_halt",
                        "untracked position found; entries halted until resolved",
                        severity="critical",
                        symbols=symbols,
                    )

            if not self.state.open_trades and not self.state.reconcile_required:
                self.state.reconcile_required = False
            self.store.save(self.state)

            if report.missing_positions or report.stale_pending_entries or report.qty_adjustments:
                await self.alerts.notify(
                    "reconciliation_attention",
                    "reconciliation changed or closed tracked trades",
                    severity="warning",
                    report=report.summary(),
                )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def next_candle_close(now: datetime, interval: pd.Timedelta) -> datetime:
    now = _utc(now)
    seconds = interval.total_seconds()
    epoch = now.timestamp()
    next_epoch = (int(epoch // seconds) + 1) * seconds
    return datetime.fromtimestamp(next_epoch, tz=UTC)


def make_trade_id() -> str:
    return f"trd-{uuid.uuid4().hex[:20]}"


def _trade_order_ids(trade: Trade) -> list[str]:
    return [
        order_id
        for order_id in (
            trade.sl_order_id,
            trade.tp1_order_id,
            trade.tp2_order_id,
            trade.be_stop_order_id,
        )
        if order_id
    ]


def _find_open_stop(
    orders: Iterable[OrderSnapshot],
    symbol: str,
    expected_price: float,
    preferred_id: str | None,
    *,
    side: str = "short",
) -> OrderSnapshot | None:
    expected_side = "buy" if side == "short" else "sell"
    candidates = [
        order
        for order in orders
        if order.symbol == symbol
        and order.side.lower() == expected_side
        and order.reduce_only
        and order.is_stop
        and order.is_open
    ]
    for order in candidates:
        if preferred_id and order.id == preferred_id:
            if order.stop_price is None or order.price_matches(expected_price, tolerance_pct=0.002):
                return order
    for order in candidates:
        if order.price_matches(expected_price, tolerance_pct=0.002):
            return order
    return None


def _find_open_limit_exit(
    orders: Iterable[OrderSnapshot],
    symbol: str,
    price: float,
    preferred_id: str | None,
    *,
    side: str = "short",
) -> OrderSnapshot | None:
    expected_side = "buy" if side == "short" else "sell"
    candidates = [
        order
        for order in orders
        if order.symbol == symbol
        and order.side.lower() == expected_side
        and order.reduce_only
        and not order.is_stop
        and order.is_open
    ]
    for order in candidates:
        if preferred_id and order.id == preferred_id:
            if order.price is None or order.price_matches(price, tolerance_pct=0.002):
                return order
    for order in candidates:
        if order.price_matches(price, tolerance_pct=0.002):
            return order
    return None


def _resolved_fee_kind(fill: OrderFill | None, default: str) -> str:
    if fill is not None and fill.fee_kind in ("maker", "taker"):
        return fill.fee_kind
    return default


def _gate_block_reason(reason: str) -> str:
    text = reason.lower()
    if "maximum concurrent" in text:
        return "max_positions"
    if "cooldown" in text:
        return "cooldown"
    if "kill-switch" in text or "drawdown" in text:
        return "kill_switch"
    if "reconciliation" in text:
        return "reconcile"
    return "other"


def _is_open_status(status: str) -> bool:
    return status.lower() in (
        "open",
        "new",
        "partially_filled",
        "triggered",
        "untriggered",
        "pending",
    )


def _is_filled(status: str) -> bool:
    return status.lower() in ("closed", "filled")


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resistance Sweep & Candle Suppression long/short bot"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate and print configuration without connecting to an exchange",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ValidationError as exc:
        print("Configuration error:", file=sys.stderr)
        for error in exc.errors(include_url=False, include_input=False):
            location = ".".join(str(part) for part in error.get("loc", ()))
            print(f"  {location}: {error.get('msg')}", file=sys.stderr)
        return 2

    if args.check:
        print(json.dumps(settings.safe_summary(), indent=2, default=str))
        print("\nStrategy parameters:")
        print(json.dumps(settings.strategy_params(), indent=2, default=str))
        return 0

    if settings.trading_mode == "backtest":
        print(
            "TRADING_MODE=backtest: run `python backtest.py --help` instead of main.py",
            file=sys.stderr,
        )
        return 2

    try:
        asyncio.run(TradingBot(settings).run())
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Fatal bot error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
