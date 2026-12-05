"""Lightweight, serializable funnel telemetry shared by live and backtest runs.

The counters are deliberately simple integers.  They can live inside the bot
state file, be merged from JSONL event logs, or be carried in memory by the
backtester.  `reporter.py` consumes the same structure from every source.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict


class FunnelCounters(BaseModel):
    """Cumulative signal-to-execution funnel counters."""

    model_config = ConfigDict(extra="ignore")

    # Cycle / signal generation
    cycles: int = 0
    candles_evaluated: int = 0
    signals: int = 0
    rejected_htf: int = 0
    no_swing: int = 0
    rejected_sweep: int = 0
    failed_suppression: int = 0
    failed_confirmation: int = 0
    invalid_atr: int = 0
    invalid_stop: int = 0
    insufficient_data: int = 0

    # Entry blockers
    blocked_max_positions: int = 0
    blocked_cooldown: int = 0
    blocked_kill_switch: int = 0
    blocked_reconcile: int = 0
    blocked_existing_position: int = 0
    blocked_exchange_position: int = 0
    blocked_sizing: int = 0
    blocked_stale_signal: int = 0

    # Order / execution
    limit_timeouts: int = 0
    entry_not_filled: int = 0
    entries: int = 0
    maker_entries: int = 0
    market_fallbacks: int = 0

    # Last observation, useful for structured log lines
    last_outcome: str = ""
    last_symbol: str = ""
    last_evaluation_at: datetime | None = None

    _OUTCOME_FIELDS: ClassVar[dict[str, str]] = {
        "rejected_htf": "rejected_htf",
        "no_swing": "no_swing",
        "rejected_sweep": "rejected_sweep",
        "failed_suppression": "failed_suppression",
        "failed_confirmation": "failed_confirmation",
        "invalid_atr": "invalid_atr",
        "invalid_stop": "invalid_stop",
        "insufficient_data": "insufficient_data",
        "signal": "signals",
    }
    _BLOCK_FIELDS: ClassVar[dict[str, str]] = {
        "max_positions": "blocked_max_positions",
        "cooldown": "blocked_cooldown",
        "kill_switch": "blocked_kill_switch",
        "reconcile": "blocked_reconcile",
        "existing_position": "blocked_existing_position",
        "exchange_position": "blocked_exchange_position",
        "sizing": "blocked_sizing",
        "stale_signal": "blocked_stale_signal",
    }

    def record_outcome(
        self,
        outcome: str,
        *,
        symbol: str = "",
        at: datetime | None = None,
    ) -> None:
        """Record one evaluated confirmation candle and its outcome."""

        self.candles_evaluated += 1
        self.last_outcome = outcome
        self.last_symbol = symbol
        self.last_evaluation_at = at or datetime.now(UTC)
        field_name = self._OUTCOME_FIELDS.get(outcome)
        if field_name:
            setattr(self, field_name, getattr(self, field_name) + 1)

    def record_block(self, reason: str, *, symbol: str = "") -> None:
        """Record an entry that was blocked after a signal or evaluation."""

        field_name = self._BLOCK_FIELDS.get(reason)
        if field_name:
            setattr(self, field_name, getattr(self, field_name) + 1)
        self.last_symbol = symbol

    def record_limit_timeout(self, *, symbol: str = "") -> None:
        self.limit_timeouts += 1
        self.last_symbol = symbol

    def record_entry_not_filled(self, *, symbol: str = "") -> None:
        self.entry_not_filled += 1
        self.last_symbol = symbol

    def record_entry(self, *, used_market: bool, symbol: str = "") -> None:
        self.entries += 1
        if used_market:
            self.market_fallbacks += 1
        else:
            self.maker_entries += 1
        self.last_symbol = symbol

    def merge(self, other: FunnelCounters) -> FunnelCounters:
        """Merge another counter snapshot (used for event-log windows)."""

        for name in type(self).model_fields:
            if name.startswith("last_"):
                continue
            setattr(self, name, getattr(self, name) + getattr(other, name))
        if other.last_evaluation_at is not None:
            if (
                self.last_evaluation_at is None
                or other.last_evaluation_at > self.last_evaluation_at
            ):
                self.last_evaluation_at = other.last_evaluation_at
                self.last_outcome = other.last_outcome
                self.last_symbol = other.last_symbol
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def total_rejections(self) -> int:
        return sum(
            getattr(self, name)
            for name in (
                "rejected_htf",
                "no_swing",
                "rejected_sweep",
                "failed_suppression",
                "failed_confirmation",
                "invalid_atr",
                "invalid_stop",
                "insufficient_data",
            )
        )

    def total_blocked(self) -> int:
        return sum(
            value for name, value in self.model_dump().items() if name.startswith("blocked_")
        )

    def conversion_rates(self) -> dict[str, float | None]:
        """Rates expressed as percentages for the report tables."""

        def pct(numerator: int, denominator: int) -> float | None:
            return round(100.0 * numerator / denominator, 2) if denominator else None

        return {
            "signal_rate_pct": pct(self.signals, self.candles_evaluated),
            "entry_rate_pct": pct(self.entries, self.signals),
            "maker_fill_rate_pct": pct(
                self.maker_entries, max(self.maker_entries + self.market_fallbacks, 1)
            ),
            "limit_timeout_rate_pct": pct(
                self.limit_timeouts,
                max(self.maker_entries + self.market_fallbacks, 1),
            ),
        }


def empty_funnel() -> FunnelCounters:
    return FunnelCounters()


def funnel_from_events(events: list[dict[str, Any]]) -> FunnelCounters:
    """Build funnel counters from structured JSONL event records."""

    counters = FunnelCounters()
    seen_entries: set[str] = set()
    for event in events:
        name = str(event.get("event") or "")
        data = event.get("data") if isinstance(event.get("data"), dict) else event
        symbol = str(data.get("symbol") or "")
        if name == "signal_evaluated":
            outcome = str(data.get("outcome") or "evaluated")
            counters.record_outcome(outcome, symbol=symbol, at=_event_time(event))
        elif name == "entry_blocked":
            counters.record_block(str(data.get("reason") or "other"), symbol=symbol)
        elif name == "limit_timeout":
            counters.record_limit_timeout(symbol=symbol)
        elif name == "entry_not_filled":
            counters.record_entry_not_filled(symbol=symbol)
        elif name in ("entry", "entry_executed"):
            trade_id = str(data.get("trade_id") or "")
            if trade_id and trade_id in seen_entries:
                continue
            if trade_id:
                seen_entries.add(trade_id)
            counters.record_entry(
                used_market=bool(data.get("used_market")),
                symbol=symbol,
            )
        elif name == "scan_cycle":
            counters.cycles += 1
    return counters


def _event_time(event: dict[str, Any]) -> datetime | None:
    raw = event.get("ts") or event.get("timestamp") or event.get("at")
    if not raw:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=UTC)
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)
