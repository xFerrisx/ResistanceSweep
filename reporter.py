"""Automated performance, funnel, and trade-narrative reporting.

The same reporter consumes:

* live/demo state (``BotState``) plus structured JSONL event logs;
* an in-memory backtest result; or
* a saved backtest directory (``trades.json``, ``funnel.json``,
  ``equity_curve.csv``, ``run_config.json``).

It writes Markdown, JSON, and a compact alert digest.  No trading logic lives
here, and the module is safe to run while the bot is stopped.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from config import Settings
from state_store import BotState, ExitFill, StateStore, Trade
from telemetry import FunnelCounters, funnel_from_events

REPORT_SCHEMA_VERSION = 1

EXIT_CLASSES = (
    "Full Stop-Out",
    "TP1 + Breakeven Stop",
    "TP1 + TP2 Full Target",
    "Kill-Switch/Manual Exit",
    "Other",
)

CLASSIFICATION_ORDER = {name: index for index, name in enumerate(EXIT_CLASSES)}


@dataclass
class ReportData:
    """Normalized input shared by live, saved-backtest, and in-memory reports."""

    mode: str
    source: str
    generated_at: datetime
    period_start: datetime | None
    period_end: datetime | None
    initial_equity: float
    final_equity: float
    trades: list[Trade]
    equity_points: list[tuple[datetime, float]]
    funnel: FunnelCounters
    symbols: list[str]
    events: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    funnel_source: str = "state_store"


@dataclass
class TradeAnalytics:
    trade: Trade
    classification: str
    base_symbol: str
    gross_pnl: float
    net_pnl: float
    net_pct: float
    total_fees: float
    maker_fees: float
    taker_fees: float
    slippage_cost: float
    hold_seconds: float
    mae_r: float
    mfe_r: float
    narrative: str

    def as_dict(self) -> dict[str, Any]:
        trade = self.trade
        return {
            "trade_id": trade.id,
            "symbol": trade.symbol,
            "base_symbol": self.base_symbol,
            "classification": self.classification,
            "signal_time": _iso(trade.signal_time),
            "opened_at": _iso(trade.opened_at),
            "closed_at": _iso(trade.closed_at),
            "side": trade.side,
            "entry_price": _round(trade.entry_price),
            "entry_was_maker": trade.entry_was_maker,
            "signal_entry_reference": _round(trade.signal_entry_reference),
            "qty": _round(trade.qty),
            "initial_stop": _round(trade.initial_stop),
            "tp1_price": _round(trade.tp1_price),
            "tp2_price": _round(trade.tp2_price),
            "tp1_hit": trade.tp1_hit,
            "close_reason": trade.close_reason,
            "gross_pnl": _round(self.gross_pnl),
            "total_fees": _round(self.total_fees),
            "maker_fees": _round(self.maker_fees),
            "taker_fees": _round(self.taker_fees),
            "slippage_cost": _round(self.slippage_cost),
            "net_pnl": _round(self.net_pnl),
            "net_pct": _round(self.net_pct),
            "r_multiple": _round(trade.r_multiple),
            "mae_r": _round(self.mae_r),
            "mfe_r": _round(self.mfe_r),
            "hold_seconds": _round(self.hold_seconds),
            "needs_review": trade.needs_review,
            "exits": [
                {
                    "timestamp": _iso(fill.timestamp),
                    "price": _round(fill.price),
                    "qty": _round(fill.qty),
                    "fee": _round(fill.fee),
                    "fee_kind": _fee_kind(fill),
                    "slippage_cost": _round(fill.slippage_cost),
                    "reason": fill.reason,
                }
                for fill in trade.exits
            ],
            "narrative": self.narrative,
        }


@dataclass
class ReportArtifacts:
    markdown_path: Path
    json_path: Path
    digest_path: Path
    digest: str
    payload: dict[str, Any]


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------


def build_live_report(
    settings: Settings,
    *,
    state: BotState | None = None,
    mode: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    log_path: str | Path | None = None,
) -> ReportData:
    """Build a report from the persisted bot state and its JSONL event log."""

    if state is None:
        state = StateStore(settings.resolved_state_file()).load()
    now = datetime.now(UTC)
    explicit_until = until is not None
    since = _aware_utc(since) if since else None
    until = _aware_utc(until) if until else now
    events_path = Path(log_path) if log_path else settings.resolved_log_file()
    events = read_jsonl_events(events_path, since=since, until=until)

    trades = [
        trade
        for trade in state.closed_trades
        if trade.closed_at is not None
        and (since is None or _aware_utc(trade.closed_at) >= since)
        and _aware_utc(trade.closed_at) <= until
    ]
    trades.sort(key=lambda trade: _aware_utc(trade.closed_at))  # type: ignore[arg-type,return-value]
    equity_points = _state_equity_points(state, since=since, until=until)
    initial_equity = _initial_equity(equity_points, trades, fallback=state.last_equity or 0.0)
    final_equity = _final_equity(equity_points, initial_equity, trades)

    funnel_source = "state_store"
    funnel = state.funnel.model_copy(deep=True)
    if since is not None or explicit_until:
        event_funnel = funnel_from_events(events) if events else FunnelCounters()
        if event_funnel.candles_evaluated or event_funnel.entries:
            funnel = event_funnel
            funnel_source = "event_log_window"
        else:
            funnel_source = "state_store_cumulative_no_signal_events_in_window"

    if not funnel.cycles and state.funnel.cycles:
        funnel.cycles = state.funnel.cycles
    symbols = _merge_symbols(settings.symbols, [trade.symbol for trade in trades])
    period_start = since or _earliest_time(trades, equity_points)
    period_end = until
    return ReportData(
        mode=mode or settings.trading_mode,
        source="state_store+event_log",
        generated_at=now,
        period_start=period_start,
        period_end=period_end,
        initial_equity=initial_equity,
        final_equity=final_equity,
        trades=trades,
        equity_points=equity_points,
        funnel=funnel,
        symbols=symbols,
        events=events,
        metadata={
            "open_trades": len(state.open_trades),
            "consecutive_losses": state.consecutive_losses,
            "cooldown_until": _iso(state.cooldown_until),
            "kill_switch_until": _iso(state.kill_switch_until),
            "last_report_at": _iso(state.last_report_at),
            "state_mode": state.mode,
            "events_file": str(events_path),
            "event_count": len(events),
            "event_summary": _event_summary(events),
            "funnel_source": funnel_source,
        },
        funnel_source=funnel_source,
    )


def build_backtest_report(
    result: Any,
    settings: Settings,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> ReportData:
    """Build a report from an in-memory ``BacktestResult``-like object."""

    since = _aware_utc(since) if since else None
    explicit_until = _aware_utc(until) if until else None
    query_until = explicit_until or datetime.now(UTC)
    run_config = getattr(result, "run_config", {}) or {}
    trades = [
        trade
        for trade in getattr(result, "trades", [])
        if trade.closed_at is not None
        and (since is None or _aware_utc(trade.closed_at) >= since)
        and _aware_utc(trade.closed_at) <= query_until
    ]
    trades.sort(key=lambda trade: _aware_utc(trade.closed_at))  # type: ignore[arg-type,return-value]
    equity_points = _dataframe_equity_points(
        getattr(result, "equity_curve", pd.DataFrame()), since=since, until=query_until
    )
    configured_initial = float(run_config.get("initial_equity", settings.backtest_initial_equity))
    initial_equity = (
        equity_points[0][1] if since is not None and equity_points else configured_initial
    )
    final_equity = _final_equity(equity_points, initial_equity, trades)
    funnel = getattr(result, "funnel", FunnelCounters())
    return ReportData(
        mode="backtest",
        source="backtest_result",
        generated_at=datetime.now(UTC),
        period_start=since or _earliest_time(trades, equity_points),
        period_end=(explicit_until or _latest_time(trades, equity_points) or datetime.now(UTC)),
        initial_equity=initial_equity,
        final_equity=final_equity,
        trades=trades,
        equity_points=equity_points,
        funnel=funnel.model_copy(deep=True),
        symbols=_merge_symbols(
            list(run_config.get("symbols", settings.symbols)),
            [trade.symbol for trade in trades],
        ),
        metadata={
            "metrics": getattr(result, "metrics", {}),
            "run_config": run_config,
            "funnel_source": "backtest_full_run",
        },
        funnel_source="backtest_full_run",
    )


def build_backtest_dir_report(
    backtest_dir: str | Path,
    *,
    mode: str = "backtest",
    since: datetime | None = None,
    until: datetime | None = None,
) -> ReportData:
    """Load a saved backtest directory and build a report without rerunning it."""

    root = Path(backtest_dir)
    trades_path = root / "trades.json"
    if not trades_path.exists():
        raise FileNotFoundError(
            f"{trades_path} not found. Re-run backtest.py with this reporter version."
        )
    raw_trades = json.loads(trades_path.read_text(encoding="utf-8"))
    trades = [Trade.model_validate(item) for item in raw_trades]
    funnel_path = root / "funnel.json"
    funnel = (
        FunnelCounters.model_validate(json.loads(funnel_path.read_text(encoding="utf-8")))
        if funnel_path.exists()
        else FunnelCounters()
    )
    config_path = root / "run_config.json"
    run_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    equity_path = root / "equity_curve.csv"
    equity_frame = pd.read_csv(equity_path) if equity_path.exists() else pd.DataFrame()
    since = _aware_utc(since) if since else None
    explicit_until = _aware_utc(until) if until else None
    query_until = explicit_until or datetime.now(UTC)
    trades = [
        trade
        for trade in trades
        if trade.closed_at is not None
        and (since is None or _aware_utc(trade.closed_at) >= since)
        and _aware_utc(trade.closed_at) <= query_until
    ]
    trades.sort(key=lambda trade: _aware_utc(trade.closed_at))  # type: ignore[arg-type,return-value]
    equity_points = _dataframe_equity_points(equity_frame, since=since, until=query_until)
    configured_initial = float(run_config.get("initial_equity", 0.0) or 0.0)
    if configured_initial <= 0:
        configured_initial = equity_points[0][1] if equity_points else 0.0
    initial_equity = (
        equity_points[0][1] if since is not None and equity_points else configured_initial
    )
    final_equity = _final_equity(equity_points, initial_equity, trades)
    metrics: dict[str, Any] = {}
    metrics_path = root / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return ReportData(
        mode=mode,
        source="backtest_directory",
        generated_at=datetime.now(UTC),
        period_start=since or _earliest_time(trades, equity_points),
        period_end=(explicit_until or _latest_time(trades, equity_points) or datetime.now(UTC)),
        initial_equity=initial_equity,
        final_equity=final_equity,
        trades=trades,
        equity_points=equity_points,
        funnel=funnel,
        symbols=_merge_symbols(
            list(run_config.get("symbols", [])),
            [trade.symbol for trade in trades],
        ),
        metadata={
            "metrics": metrics,
            "run_config": run_config,
            "backtest_dir": str(root),
            "funnel_source": "backtest_full_run",
        },
        funnel_source="backtest_full_run",
    )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_report(
    data: ReportData,
    output_dir: str | Path = "reports",
) -> ReportArtifacts:
    """Render Markdown/JSON/digest files and return their paths and payload."""

    analytics = [analyze_trade(trade, data.initial_equity) for trade in data.trades]
    analytics.sort(
        key=lambda item: _aware_utc(
            item.trade.opened_at or item.trade.closed_at or datetime.now(UTC)
        )
    )
    for index, item in enumerate(analytics, start=1):
        item.narrative = _trade_narrative(item, index)
    overall = aggregate(analytics, data.equity_points, data.initial_equity)
    per_symbol = _per_symbol_metrics(analytics, data.initial_equity, data.symbols)
    classification = _exit_classification(analytics)
    payload = _payload(data, analytics, overall, per_symbol, classification)
    markdown = _render_markdown(payload, analytics)
    digest = _render_digest(payload)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = data.generated_at.astimezone(UTC).strftime("%Y%m%d_%H%M%S_%f")
    markdown_path = directory / f"report_{stamp}.md"
    json_path = directory / f"report_{stamp}.json"
    digest_path = directory / f"report_{stamp}_digest.txt"
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(
        json.dumps(payload, indent=2, default=str, allow_nan=False),
        encoding="utf-8",
    )
    digest_path.write_text(digest, encoding="utf-8")
    return ReportArtifacts(
        markdown_path=markdown_path,
        json_path=json_path,
        digest_path=digest_path,
        digest=digest,
        payload=payload,
    )


def analyze_trade(trade: Trade, initial_equity: float) -> TradeAnalytics:
    gross = float(trade.gross_pnl)
    fee_breakdown = _fee_breakdown(trade)
    total_fees = fee_breakdown["total"]
    net = gross - total_fees
    slippage = float(trade.entry_slippage_cost) + sum(
        float(fill.slippage_cost) for fill in trade.exits
    )
    hold_seconds = 0.0
    if trade.opened_at and trade.closed_at:
        hold_seconds = max(
            0.0,
            (_aware_utc(trade.closed_at) - _aware_utc(trade.opened_at)).total_seconds(),
        )
    return TradeAnalytics(
        trade=trade,
        classification=classify_trade(trade),
        base_symbol=base_symbol(trade.symbol),
        gross_pnl=gross,
        net_pnl=net,
        net_pct=(net / initial_equity * 100.0) if initial_equity > 0 else 0.0,
        total_fees=total_fees,
        maker_fees=fee_breakdown["maker"],
        taker_fees=fee_breakdown["taker"],
        slippage_cost=slippage,
        hold_seconds=hold_seconds,
        mae_r=float(trade.mae_r),
        mfe_r=float(trade.mfe_r),
        narrative="",
    )


def classify_trade(trade: Trade) -> str:
    reason = (trade.close_reason or "").lower()
    if reason == "stop_loss" and not trade.tp1_hit:
        return "Full Stop-Out"
    if trade.tp1_hit and reason == "take_profit_2":
        return "TP1 + TP2 Full Target"
    if trade.tp1_hit and reason in ("breakeven_stop", "stop_loss"):
        return "TP1 + Breakeven Stop"
    if reason in {
        "daily_kill_switch",
        "daily_kill_switch_recovery",
        "shutdown_close_positions",
        "manual",
        "end_of_data",
        "reconciled_flat",
        "reconciled_exchange_flat",
        "protective_stop_failed",
        "breakeven_stop_failed",
        "stop_replacement_failed",
        "flatten",
    }:
        return "Kill-Switch/Manual Exit"
    return "Other"


def base_symbol(symbol: str) -> str:
    return symbol.split("/", 1)[0].upper()


def aggregate(
    analytics: list[TradeAnalytics],
    equity_points: Iterable[tuple[datetime, float]],
    initial_equity: float,
) -> dict[str, Any]:
    net = sum(item.net_pnl for item in analytics)
    gross = sum(item.gross_pnl for item in analytics)
    fees = sum(item.total_fees for item in analytics)
    maker = sum(item.maker_fees for item in analytics)
    taker = sum(item.taker_fees for item in analytics)
    slippage = sum(item.slippage_cost for item in analytics)
    wins = [item for item in analytics if item.net_pnl > 0]
    losses = [item for item in analytics if item.net_pnl < 0]
    gross_profit = sum(item.net_pnl for item in wins)
    gross_loss = sum(item.net_pnl for item in losses)
    profit_factor = (
        gross_profit / abs(gross_loss)
        if gross_loss < 0
        else (float("inf") if gross_profit > 0 else 0.0)
    )
    r_values = [item.trade.r_multiple for item in analytics]
    hold_values = [item.hold_seconds for item in analytics]
    points = list(equity_points)
    ending_equity = points[-1][1] if points else initial_equity + net
    return {
        "initial_equity": _round(initial_equity),
        "final_equity": _round(ending_equity),
        "net_pnl": _round(net),
        "net_pnl_pct": _round((net / initial_equity * 100.0) if initial_equity else 0.0),
        "gross_pnl": _round(gross),
        "total_fees": _round(fees),
        "maker_fees": _round(maker),
        "taker_fees": _round(taker),
        "slippage_cost": _round(slippage),
        "trades": len(analytics),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": _round(100.0 * len(wins) / len(analytics) if analytics else 0.0),
        "profit_factor": _json_number(profit_factor),
        "expectancy_r": _round(float(sum(r_values) / len(r_values)) if r_values else 0.0),
        "max_drawdown_pct": _round(max_drawdown_pct(points)),
        "average_hold_seconds": _round(
            float(sum(hold_values) / len(hold_values)) if hold_values else 0.0
        ),
        "average_mae_r": _round(
            float(sum(item.mae_r for item in analytics) / len(analytics)) if analytics else 0.0
        ),
        "average_mfe_r": _round(
            float(sum(item.mfe_r for item in analytics) / len(analytics)) if analytics else 0.0
        ),
    }


def max_drawdown_pct(points: Iterable[tuple[datetime, float]]) -> float:
    values = [float(value) for _, value in points if value > 0]
    if not values:
        return 0.0
    peak = values[0]
    worst = 0.0
    for value in values[1:]:
        peak = max(peak, value)
        if peak > 0:
            worst = min(worst, value / peak - 1.0)
    return abs(worst * 100.0)


# ---------------------------------------------------------------------------
# Event log and source helpers
# ---------------------------------------------------------------------------


def read_jsonl_events(
    path: str | Path,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> list[dict[str, Any]]:
    """Read current and rotated JSONL logs, filtering by log timestamp."""

    base = Path(path)
    candidates = sorted(base.parent.glob(base.name + "*"))
    if base not in candidates and base.exists():
        candidates.append(base)
    since = _aware_utc(since) if since else None
    until = _aware_utc(until) if until else None
    events: list[dict[str, Any]] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            with candidate.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    timestamp = _event_timestamp(event)
                    if since and (timestamp is None or timestamp < since):
                        continue
                    if until and timestamp and timestamp > until:
                        continue
                    events.append(event)
        except OSError:
            continue
    events.sort(key=lambda event: _event_timestamp(event) or datetime.min.replace(tzinfo=UTC))
    return events


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _payload(
    data: ReportData,
    analytics: list[TradeAnalytics],
    overall: dict[str, Any],
    per_symbol: dict[str, dict[str, Any]],
    classification: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    quality = {
        "trades_missing_signal_context": sum(
            1
            for item in analytics
            if item.trade.side == "short"
            and item.trade.swing_high <= 0
            or item.trade.side == "long"
            and item.trade.swing_low <= 0
        ),
        "trades_with_zero_excursion": sum(
            1 for item in analytics if item.trade.mae_r == 0 and item.trade.mfe_r == 0
        ),
        "trades_with_zero_slippage_attribution": sum(
            1
            for item in analytics
            if item.slippage_cost == 0 and item.trade.entry_slippage_cost == 0
        ),
        "fee_note": (
            "Fees are the recorded exchange order fees where available and "
            "configured maker/taker estimates otherwise."
        ),
    }
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": _iso(data.generated_at),
        "mode": data.mode,
        "source": data.source,
        "period": {
            "start": _iso(data.period_start),
            "end": _iso(data.period_end),
        },
        "symbols": data.symbols,
        "initial_equity": _round(data.initial_equity),
        "final_equity": _round(data.final_equity),
        "funnel": {
            **data.funnel.as_dict(),
            "conversion": data.funnel.conversion_rates(),
            "source": data.funnel_source,
        },
        "exit_classification": classification,
        "overall": overall,
        "per_symbol": per_symbol,
        "trades": [item.as_dict() for item in analytics],
        "metadata": data.metadata,
        "data_quality": quality,
    }


def _render_markdown(payload: dict[str, Any], analytics: list[TradeAnalytics]) -> str:
    overall = payload["overall"]
    period = payload["period"]
    funnel = payload["funnel"]
    lines = [
        "# Resistance Sweep & Candle Suppression — Performance Report",
        "",
        f"**Generated:** {payload['generated_at']}  ",
        f"**Mode / source:** `{payload['mode']}` / `{payload['source']}`  ",
        f"**Period:** {period['start'] or 'n/a'} → {period['end'] or 'n/a'}  ",
        f"**Symbols:** {', '.join(payload['symbols']) or 'n/a'}",
        "",
        "## Executive summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Net PnL | {_money(overall['net_pnl'])} ({_pct(overall['net_pnl_pct'])}) |",
        f"| Ending equity | {_money(overall['final_equity'])} |",
        f"| Trades | {overall['trades']} |",
        f"| Win rate | {_pct_plain(overall['win_rate_pct'])} |",
        f"| Profit factor | {_profit_factor(overall)} |",
        f"| Expectancy | {_r(overall['expectancy_r'])} |",
        f"| Max drawdown | {_pct_plain(overall['max_drawdown_pct'])} |",
        f"| Average hold | {_duration(overall['average_hold_seconds'])} |",
        f"| Average MAE / MFE | {_r(overall['average_mae_r'])} / {_r(overall['average_mfe_r'])} |",
        "",
        "## Signal & execution funnel",
        "",
        "| Stage | Count |",
        "|---|---:|",
        f"| 15m scan cycles | {funnel['cycles']} |",
        f"| Confirmation candles evaluated | {funnel['candles_evaluated']} |",
        f"| Rejected by 1H EMA(200) | {funnel['rejected_htf']} |",
        f"| No confirmed swing high | {funnel['no_swing']} |",
        f"| Sweep condition failed | {funnel['rejected_sweep']} |",
        f"| Suppression geometry failed | {funnel['failed_suppression']} |",
        f"| Confirmation delayed/failed | {funnel['failed_confirmation']} |",
        f"| Invalid ATR / stop | {funnel['invalid_atr'] + funnel['invalid_stop']} |",
        f"| Signals generated | {funnel['signals']} |",
        f"| Blocked — max positions | {funnel['blocked_max_positions']} |",
        f"| Blocked — loss cooldown | {funnel['blocked_cooldown']} |",
        f"| Blocked — kill-switch | {funnel['blocked_kill_switch']} |",
        f"| Blocked — reconciliation | {funnel['blocked_reconcile']} |",
        f"| Blocked — sizing | {funnel['blocked_sizing']} |",
        f"| Limit-order timeouts | {funnel['limit_timeouts']} |",
        f"| Executed entries | {funnel['entries']} |",
        f"| Maker entries | {funnel['maker_entries']} |",
        f"| Market fallbacks | {funnel['market_fallbacks']} |",
        "",
        f"Signal rate: {_pct_plain(funnel['conversion'].get('signal_rate_pct'))}; "
        f"entry conversion: {_pct_plain(funnel['conversion'].get('entry_rate_pct'))}; "
        f"maker fill rate: {_pct_plain(funnel['conversion'].get('maker_fill_rate_pct'))}.",
        "",
        "## Exit classification",
        "",
        "| Classification | Trades | Share | Net PnL |",
        "|---|---:|---:|---:|",
    ]
    for name in EXIT_CLASSES:
        item = payload["exit_classification"].get(
            name, {"count": 0, "share_pct": 0.0, "net_pnl": 0.0}
        )
        lines.append(
            f"| {name} | {item['count']} | {_pct_plain(item['share_pct'])} | {_money(item['net_pnl'])} |"
        )

    lines += [
        "",
        "## Execution cost attribution",
        "",
        "| Component | Amount |",
        "|---|---:|",
        f"| Gross PnL (execution prices) | {_money(overall['gross_pnl'])} |",
        f"| Maker fees | {_money(overall['maker_fees'])} |",
        f"| Taker fees | {_money(overall['taker_fees'])} |",
        f"| Total fees | {_money(overall['total_fees'])} |",
        f"| Adverse slippage cost | {_money(overall['slippage_cost'])} |",
        f"| **Net PnL** | **{_money(overall['net_pnl'])}** |",
        "",
        "## Per-symbol metrics",
        "",
        "| Symbol | Net PnL | Net % | Trades | Win rate | PF | Expectancy | Max DD | Avg hold | MAE / MFE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for symbol, item in payload["per_symbol"].items():
        lines.append(
            f"| {symbol} | {_money(item['net_pnl'])} | {_pct(item['net_pnl_pct'])} | "
            f"{item['trades']} | {_pct_plain(item['win_rate_pct'])} | {_profit_factor(item)} | "
            f"{_r(item['expectancy_r'])} | {_pct_plain(item['max_drawdown_pct'])} | "
            f"{_duration(item['average_hold_seconds'])} | "
            f"{_r(item['average_mae_r'])} / {_r(item['average_mfe_r'])} |"
        )

    lines += [
        "",
        "### Per-symbol execution costs",
        "",
        "| Symbol | Gross PnL | Maker fees | Taker fees | Slippage | Net PnL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for symbol, item in payload["per_symbol"].items():
        lines.append(
            f"| {symbol} | {_money(item['gross_pnl'])} | {_money(item['maker_fees'])} | "
            f"{_money(item['taker_fees'])} | {_money(item['slippage_cost'])} | "
            f"{_money(item['net_pnl'])} |"
        )

    lines += [
        "",
        "## Chronological trade narrative",
        "",
    ]
    if not analytics:
        lines.append("_No closed trades in this report window._")
    for item in analytics:
        lines.append(item.narrative)
        lines.append("")

    lines += [
        "---",
        "",
        "### Notes",
        "",
        "- Gross PnL uses actual recorded fill prices, so adverse slippage is already embedded in gross; "
        "the slippage line attributes the execution shortfall versus the intended reference.",
        "- MAE/MFE are measured in initial-risk units (R). A positive MAE is adverse excursion; "
        "a positive MFE is favorable excursion. Live excursions are sampled at the monitor "
        "cadence; backtest excursions use each bar's high/low.",
        "- Funding payments are not included in backtest results and are reflected in live account equity only.",
        "- A backtest is a hypothesis, not a guarantee of live performance.",
    ]
    return "\n".join(lines) + "\n"


def _render_digest(payload: dict[str, Any]) -> str:
    overall = payload["overall"]
    funnel = payload["funnel"]
    classification = payload["exit_classification"]
    period = payload["period"]
    trade_word = "trade" if overall["trades"] == 1 else "trades"
    lines = [
        f"Resistance Sweep report ({payload['mode']})",
        f"{_short_time(period['start'])} -> {_short_time(period['end'])}",
        (
            f"Net {_money(overall['net_pnl'])} ({_pct(overall['net_pnl_pct'])}) | "
            f"{overall['trades']} {trade_word} | WR {_pct_plain(overall['win_rate_pct'])} | "
            f"PF {_profit_factor(overall)} | Exp {_r(overall['expectancy_r'])} | "
            f"DD {_pct_plain(overall['max_drawdown_pct'])}"
        ),
        (
            f"Exits: stop {classification['Full Stop-Out']['count']} | "
            f"TP1+BE {classification['TP1 + Breakeven Stop']['count']} | "
            f"TP1+TP2 {classification['TP1 + TP2 Full Target']['count']} | "
            f"kill/manual {classification['Kill-Switch/Manual Exit']['count']}"
        ),
        (
            f"Fees {_money(overall['total_fees'])} "
            f"(maker {_money(overall['maker_fees'])} / taker {_money(overall['taker_fees'])}) | "
            f"slip {_money(overall['slippage_cost'])}"
        ),
        (
            f"Funnel: {funnel['candles_evaluated']} candles -> {funnel['signals']} signals "
            f"-> {funnel['entries']} entries ({funnel['maker_entries']} maker / "
            f"{funnel['market_fallbacks']} market), {funnel['limit_timeouts']} timeouts"
        ),
    ]
    digest = "\n".join(lines)
    return digest[:1_800]


def _trade_narrative(item: TradeAnalytics, index: int) -> str:
    trade = item.trade
    opened = _iso(trade.opened_at) or "unknown"
    lines = [
        f"### {index}. {opened} — {trade.symbol} — {trade.side.upper()} — {item.classification}",
        "",
    ]
    has_context = trade.swing_high > 0 or trade.swing_low > 0
    if has_context and trade.side == "short":
        lines.append(
            f"**Setup.** Sweep high {trade.sweep_high:.6g} against the confirmed "
            f"swing high {trade.swing_high:.6g}; sweep low {trade.sweep_low:.6g}, "
            f"ATR {trade.atr:.6g}. Upper-wick/body ratio "
            f"{trade.wick_body_ratio:.2f}x, close position "
            f"{trade.close_position:.2f}, confirmation `{trade.confirmation_mode or 'n/a'}` "
            f"(sweep volume {trade.sweep_volume_ratio:.2f}x, confirmation volume "
            f"{trade.confirmation_volume_ratio:.2f}x)."
        )
    elif has_context:
        lines.append(
            f"**Setup.** Sweep low {trade.sweep_low:.6g} against the confirmed "
            f"swing low {trade.swing_low:.6g}; sweep high {trade.sweep_high:.6g}, "
            f"ATR {trade.atr:.6g}. Lower-wick/body ratio "
            f"{trade.wick_body_ratio:.2f}x, close position "
            f"{trade.close_position:.2f}, confirmation `{trade.confirmation_mode or 'n/a'}` "
            f"(sweep volume {trade.sweep_volume_ratio:.2f}x, confirmation volume "
            f"{trade.confirmation_volume_ratio:.2f}x)."
        )
    else:
        lines.append("**Setup.** Signal context unavailable in this historical state record.")
    method = "post-only maker" if trade.entry_was_maker else "market fallback"
    lines.append(
        f"**Entry.** {method} fill at {trade.entry_price:.6g} for {trade.qty:.8g} "
        f"(signal reference {trade.signal_entry_reference:.6g}). Entry fee "
        f"{_money(trade.entry_fee)}; entry slippage cost "
        f"{_money(trade.entry_slippage_cost)}."
    )
    if trade.exits:
        lines.append("**Exit sequence.**")
        for exit_index, fill in enumerate(trade.exits, start=1):
            lines.append(
                f"{exit_index}. `{fill.reason}` — {fill.qty:.8g} @ {fill.price:.6g}, "
                f"{_fee_kind(fill)} fee {_money(fill.fee)}, "
                f"slippage {_money(fill.slippage_cost)}, "
                f"at {_iso(fill.timestamp)}."
            )
    else:
        lines.append("**Exit sequence.** No fill records available.")
    lines.append(
        f"**Result.** Gross {_money(item.gross_pnl)}, fees {_money(item.total_fees)}, "
        f"net **{_money(item.net_pnl)}** ({_pct(item.net_pct)}), "
        f"{_r(trade.r_multiple)}. MFE {_r(item.mfe_r)} / MAE {_r(item.mae_r)}. "
        f"Hold {_duration(item.hold_seconds)}."
    )
    if trade.needs_review:
        lines.append("> Reconciliation flagged this trade for operator review.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fee_breakdown(trade: Trade) -> dict[str, float]:
    maker = 0.0
    taker = 0.0
    if trade.entry_was_maker:
        maker += float(trade.entry_fee)
    else:
        taker += float(trade.entry_fee)
    for fill in trade.exits:
        if _fee_kind(fill) == "maker":
            maker += float(fill.fee)
        else:
            taker += float(fill.fee)
    return {"maker": maker, "taker": taker, "total": maker + taker}


def _fee_kind(fill: ExitFill) -> str:
    if fill.fee_kind in ("maker", "taker"):
        return fill.fee_kind
    if fill.reason in ("tp1", "take_profit_2"):
        return "maker"
    return "taker"


def _per_symbol_metrics(
    analytics: list[TradeAnalytics],
    initial_equity: float,
    configured_symbols: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    symbols = sorted(
        {base_symbol(symbol) for symbol in configured_symbols}
        | {item.base_symbol for item in analytics}
    )
    result: dict[str, dict[str, Any]] = {}
    for symbol in symbols:
        items = [item for item in analytics if item.base_symbol == symbol]
        points: list[tuple[datetime, float]] = []
        equity = initial_equity
        points.append((datetime.now(UTC), equity))
        for item in items:
            equity += item.net_pnl
            points.append((item.trade.closed_at or datetime.now(UTC), equity))
        result[symbol] = aggregate(items, points, initial_equity)
    return result


def _exit_classification(
    analytics: list[TradeAnalytics],
) -> dict[str, dict[str, Any]]:
    total = len(analytics)
    result: dict[str, dict[str, Any]] = {}
    for name in EXIT_CLASSES:
        items = [item for item in analytics if item.classification == name]
        net = sum(item.net_pnl for item in items)
        result[name] = {
            "count": len(items),
            "share_pct": _round(100.0 * len(items) / total if total else 0.0),
            "net_pnl": _round(net),
            "trades": [item.trade.id for item in items],
        }
    return result


def _state_equity_points(
    state: BotState,
    *,
    since: datetime | None,
    until: datetime,
) -> list[tuple[datetime, float]]:
    points = []
    for point in state.equity_history:
        timestamp = _aware_utc(point.timestamp)
        if since and timestamp < since:
            continue
        if timestamp <= until:
            points.append((timestamp, float(point.equity)))
    points.sort(key=lambda item: item[0])
    return points


def _dataframe_equity_points(
    frame: pd.DataFrame,
    *,
    since: datetime | None,
    until: datetime,
) -> list[tuple[datetime, float]]:
    if frame is None or frame.empty or "equity" not in frame.columns:
        return []
    working = frame.copy()
    if "timestamp" in working.columns:
        working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True, errors="coerce")
    else:
        working["timestamp"] = pd.Timestamp.now(tz="UTC")
    working = working.dropna(subset=["timestamp"])
    points = []
    for _, row in working.iterrows():
        timestamp = _aware_utc(pd.Timestamp(row["timestamp"]).to_pydatetime())
        if since and timestamp < since:
            continue
        if timestamp <= until:
            points.append((timestamp, float(row["equity"])))
    points.sort(key=lambda item: item[0])
    return points


def _initial_equity(
    points: list[tuple[datetime, float]],
    trades: list[Trade],
    *,
    fallback: float,
) -> float:
    if points:
        return float(points[0][1])
    total_net = sum(trade.realized_pnl for trade in trades)
    if fallback > 0:
        return float(fallback - total_net)
    return 0.0


def _final_equity(
    points: list[tuple[datetime, float]],
    initial_equity: float,
    trades: list[Trade],
) -> float:
    if points:
        return float(points[-1][1])
    return float(initial_equity + sum(trade.realized_pnl for trade in trades))


def _earliest_time(trades: list[Trade], points: list[tuple[datetime, float]]) -> datetime | None:
    candidates: list[datetime] = [point[0] for point in points]
    candidates.extend(
        _aware_utc(trade.opened_at) for trade in trades if trade.opened_at is not None
    )
    return min(candidates) if candidates else None


def _latest_time(trades: list[Trade], points: list[tuple[datetime, float]]) -> datetime | None:
    candidates: list[datetime] = [point[0] for point in points]
    candidates.extend(
        _aware_utc(trade.closed_at) for trade in trades if trade.closed_at is not None
    )
    return max(candidates) if candidates else None


def _merge_symbols(*groups: Iterable[str]) -> list[str]:
    result: list[str] = []
    for group in groups:
        for symbol in group:
            if symbol and symbol not in result:
                result.append(symbol)
    return result


def _event_summary(events: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for event in events:
        name = str(event.get("event") or "unknown")
        summary[name] = summary.get(name, 0) + 1
    return summary


def _event_timestamp(event: dict[str, Any]) -> datetime | None:
    raw = event.get("ts") or event.get("timestamp")
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return _aware_utc(value)


def _profit_factor(metrics: dict[str, Any]) -> str:
    value = metrics.get("profit_factor")
    if value is None:
        if metrics.get("gross_pnl", 0) > 0 and metrics.get("losses", 0) == 0:
            return "inf (no losses)"
        return "0.00"
    return f"{float(value):.2f}"


def _money(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    numeric = float(value)
    sign = "-" if numeric < 0 else ""
    return f"{sign}${abs(numeric):,.2f}"


def _pct(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.2f}%"


def _pct_plain(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}%"


def _r(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.2f}R"


def _short_time(value: str | None) -> str:
    if not value:
        return "n/a"
    return value[:16].replace("T", " ") + "Z"


def _duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "n/a"
    total = int(seconds)
    hours, remainder = divmod(total, 3_600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _round(value: float | int | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return round(numeric, 8) if math.isfinite(numeric) else None


def _json_number(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return _aware_utc(value).isoformat()


def _aware_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def parse_since(value: str, *, now: datetime | None = None) -> datetime:
    """Parse ``7d``, ``24h``, ``90m``, ``30s``, or an ISO timestamp as UTC."""

    text = value.strip()
    match = re.fullmatch(r"(\d+)([smhd])", text, flags=re.IGNORECASE)
    if match:
        amount = int(match.group(1))
        unit = match.group(2).lower()
        delta = {
            "s": timedelta(seconds=amount),
            "m": timedelta(minutes=amount),
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
        }[unit]
        return (now or datetime.now(UTC)) - delta
    try:
        parsed = pd.Timestamp(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid duration or timestamp: {value!r}") from exc
    parsed = parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
    return parsed.to_pydatetime().astimezone(UTC)
