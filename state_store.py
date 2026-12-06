"""Durable state and startup reconciliation.

The bot uses a single-writer, atomically replaced JSON document.  JSON keeps
operator inspection simple and is sufficient at this trade frequency; the write
path is ``write temp -> fsync -> os.replace`` so a crash never leaves a partial
primary file.  A ``.bak`` copy of the previous state is retained.

Reconciliation is deliberately conservative:

* tracked trades whose exchange position disappeared are closed with
  ``needs_review``;
* positions with no tracked trade are reported as orphans (the runtime chooses
  to flatten or halt);
* existing stop orders are adopted by symbol/side/price, preventing duplicate
  protective stops after a restart;
* duplicate stops and stale pending-entry orders are reported so the runtime can
  cancel exactly those order IDs.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from telemetry import FunnelCounters

SCHEMA_VERSION = 1
BOT_CLIENT_ORDER_PREFIX = "rsb-"


def utc_now() -> datetime:
    return datetime.now(UTC)


class StateCorruptionError(RuntimeError):
    """Raised when neither the primary state nor its backup can be parsed."""


class BaseRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ExitFill(BaseRecord):
    price: float
    qty: float
    fee: float
    reason: str
    timestamp: datetime = Field(default_factory=utc_now)
    fee_kind: Literal["maker", "taker", "unknown"] = "unknown"
    slippage_cost: float = 0.0
    reference_price: float | None = None


class EquityPoint(BaseRecord):
    timestamp: datetime = Field(default_factory=utc_now)
    equity: float
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0


class Trade(BaseRecord):
    id: str
    symbol: str
    side: Literal["short", "long"] = "short"
    mode: str = "demo"
    status: Literal["pending_entry", "open", "closed", "aborted"] = "open"

    signal_id: str = ""
    signal_time: datetime | None = None
    opened_at: datetime | None = None
    closed_at: datetime | None = None

    # Signal context kept for the human-readable trade narrative.
    signal_entry_reference: float = 0.0
    swing_high: float = 0.0
    swing_low: float = 0.0
    sweep_high: float = 0.0
    sweep_low: float = 0.0
    atr: float = 0.0
    upper_wick: float = 0.0
    lower_wick: float = 0.0
    body: float = 0.0
    wick_body_ratio: float = 0.0
    close_position: float = 0.0
    confirmation_mode: str = ""
    sweep_volume_ratio: float = 0.0
    confirmation_volume_ratio: float = 0.0

    # Execution quality / excursion analytics.
    entry_slippage_cost: float = 0.0
    mae_r: float = 0.0
    mfe_r: float = 0.0
    mae_price: float = 0.0
    mfe_price: float = 0.0
    last_mark_price: float = 0.0
    unrealized_pnl: float = 0.0
    last_update_at: datetime | None = None

    entry_order_ids: list[str] = Field(default_factory=list)
    entry_order_id: str = ""
    entry_price: float = 0.0
    entry_fee: float = 0.0
    entry_was_maker: bool = True
    qty: float = 0.0
    remaining_qty: float = 0.0

    initial_stop: float = 0.0
    stop_price: float = 0.0
    tp1_price: float = 0.0
    tp2_price: float = 0.0
    tp1_qty: float = 0.0
    tp2_qty: float = 0.0
    breakeven_price: float = 0.0
    stop_distance: float = 0.0

    sl_order_id: str | None = None
    tp1_order_id: str | None = None
    tp2_order_id: str | None = None
    be_stop_order_id: str | None = None

    tp1_hit: bool = False
    exits: list[ExitFill] = Field(default_factory=list)
    realized_pnl: float = 0.0
    r_multiple: float = 0.0
    close_reason: str = ""

    needs_review: bool = False
    notes: list[str] = Field(default_factory=list)

    @field_validator("signal_time", "opened_at", "closed_at", mode="after")
    @classmethod
    def _utc_times(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

    @property
    def is_open(self) -> bool:
        return self.status in ("open", "pending_entry")

    @property
    def gross_pnl(self) -> float:
        direction = 1.0 if self.side == "short" else -1.0
        return sum((self.entry_price - fill.price) * fill.qty * direction for fill in self.exits)

    @property
    def total_fees(self) -> float:
        return self.entry_fee + sum(fill.fee for fill in self.exits)

    def add_exit(self, fill: ExitFill) -> None:
        self.exits.append(fill)
        self.remaining_qty = max(0.0, self.remaining_qty - fill.qty)
        self.realized_pnl = self.gross_pnl - self.total_fees
        if self.stop_distance > 0 and self.qty > 0:
            self.r_multiple = self.realized_pnl / (self.qty * self.stop_distance)

    def observe_price(self, price: float) -> None:
        """Update MAE/MFE using the trade's direction."""

        if price <= 0 or self.entry_price <= 0 or self.stop_distance <= 0:
            return
        if self.side == "short":
            adverse = price > self.entry_price
            excursion = (price - self.entry_price) / self.stop_distance
            favorable = (self.entry_price - price) / self.stop_distance
        else:
            adverse = price < self.entry_price
            excursion = (self.entry_price - price) / self.stop_distance
            favorable = (price - self.entry_price) / self.stop_distance

        if adverse:
            if self.mae_price <= 0:
                self.mae_price = price
            else:
                self.mae_price = (
                    max(self.mae_price, price)
                    if self.side == "short"
                    else min(self.mae_price, price)
                )
            self.mae_r = max(self.mae_r, excursion)
        elif favorable > 0:
            if self.mfe_price <= 0:
                self.mfe_price = price
            else:
                self.mfe_price = (
                    min(self.mfe_price, price)
                    if self.side == "short"
                    else max(self.mfe_price, price)
                )
            self.mfe_r = max(self.mfe_r, favorable)


class BotState(BaseRecord):
    schema_version: int = SCHEMA_VERSION
    mode: str = "backtest"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    open_trades: dict[str, Trade] = Field(default_factory=dict)
    closed_trades: list[Trade] = Field(default_factory=list)
    last_processed_candle: dict[str, datetime] = Field(default_factory=dict)

    consecutive_losses: int = 0
    cooldown_until: datetime | None = None
    kill_switch_until: datetime | None = None

    funnel: FunnelCounters = Field(default_factory=FunnelCounters)
    last_report_at: datetime | None = None

    equity_history: list[EquityPoint] = Field(default_factory=list)
    last_equity: float | None = None
    last_available: float | None = None
    last_unrealized_pnl: float = 0.0
    last_realized_pnl: float = 0.0
    last_heartbeat: datetime | None = None

    reconcile_required: bool = False
    reconcile_notes: list[str] = Field(default_factory=list)

    def open_trade_count(self) -> int:
        return sum(1 for trade in self.open_trades.values() if trade.status == "open")

    def has_symbol(self, symbol: str) -> bool:
        return any(trade.symbol == symbol and trade.is_open for trade in self.open_trades.values())

    def trim_closed(self, keep: int = 500) -> None:
        if len(self.closed_trades) > keep:
            self.closed_trades = self.closed_trades[-keep:]


# ---------------------------------------------------------------------------
# Exchange snapshots used during reconciliation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    symbol: str
    side: str
    contracts: float
    entry_price: float
    mark_price: float = 0.0
    unrealized_pnl: float = 0.0
    leverage: float | None = None


@dataclass(frozen=True, slots=True)
class OrderSnapshot:
    id: str
    symbol: str
    side: str
    type: str
    amount: float
    filled: float
    remaining: float
    price: float | None
    stop_price: float | None
    status: str
    reduce_only: bool
    client_order_id: str | None = None

    @property
    def is_open(self) -> bool:
        return self.status.lower() in (
            "open",
            "new",
            "partially_filled",
            "triggered",
            "untriggered",
            "pending",
        )

    @property
    def is_stop(self) -> bool:
        return (
            "stop" in self.type.lower()
            or self.stop_price is not None
            or "trigger" in self.type.lower()
        )

    def price_matches(self, expected: float, tolerance_pct: float = 0.002) -> bool:
        candidate = self.stop_price if self.is_stop else self.price
        if candidate is None or expected <= 0:
            return False
        return abs(candidate - expected) / expected <= tolerance_pct


@dataclass
class ReconcileReport:
    missing_positions: list[str] = field(default_factory=list)
    orphan_positions: list[PositionSnapshot] = field(default_factory=list)
    missing_stops: list[str] = field(default_factory=list)
    duplicate_stop_orders: list[str] = field(default_factory=list)
    missing_tp1: list[str] = field(default_factory=list)
    missing_tp2: list[str] = field(default_factory=list)
    stale_pending_entries: list[str] = field(default_factory=list)
    unknown_bot_orders: list[str] = field(default_factory=list)
    qty_adjustments: list[str] = field(default_factory=list)
    needs_operator_action: bool = False
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "missing_positions": self.missing_positions,
            "orphan_positions": [p.symbol for p in self.orphan_positions],
            "missing_stops": self.missing_stops,
            "duplicate_stop_orders": self.duplicate_stop_orders,
            "missing_tp1": self.missing_tp1,
            "missing_tp2": self.missing_tp2,
            "stale_pending_entries": self.stale_pending_entries,
            "unknown_bot_orders": self.unknown_bot_orders,
            "qty_adjustments": self.qty_adjustments,
            "needs_operator_action": self.needs_operator_action,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class StateStore:
    """Single-writer JSON state store with atomic persistence."""

    def __init__(self, path: str | Path, *, keep_backup: bool = True):
        self.path = Path(path)
        self.keep_backup = keep_backup
        self._lock = threading.RLock()
        self._state: BotState | None = None

    @property
    def state(self) -> BotState:
        with self._lock:
            if self._state is None:
                self._state = self.load()
            return self._state

    def load(self) -> BotState:
        """Load the primary state, falling back to ``.bak``.

        A corrupt primary + backup is fatal: continuing with empty state while
        exchange positions exist would be unsafe.
        """

        with self._lock:
            if not self.path.exists():
                state = BotState()
                self._state = state
                return state
            try:
                state = _read_state(self.path)
            except (json.JSONDecodeError, ValueError) as primary_error:
                backup = self.path.with_suffix(self.path.suffix + ".bak")
                if backup.exists():
                    try:
                        state = _read_state(backup)
                    except (json.JSONDecodeError, ValueError) as backup_error:
                        raise StateCorruptionError(
                            f"Both {self.path} and {backup} are corrupt: "
                            f"{primary_error}; {backup_error}"
                        ) from backup_error
                    state.reconcile_notes.append(
                        f"primary state was corrupt; recovered from {backup.name}"
                    )
                    state.reconcile_required = True
                else:
                    raise StateCorruptionError(
                        f"State file {self.path} is corrupt and no backup exists"
                    ) from primary_error
            if state.schema_version != SCHEMA_VERSION:
                raise StateCorruptionError(
                    f"Unsupported state schema {state.schema_version}; expected {SCHEMA_VERSION}"
                )
            self._state = state
            return state

    def save(self, state: BotState | None = None) -> None:
        """Atomically persist state."""

        with self._lock:
            target = state or self._state
            if target is None:
                raise RuntimeError("No state has been loaded")
            target.updated_at = utc_now()
            target.trim_closed()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = target.model_dump_json(indent=2)
            _atomic_write_text(self.path, payload, keep_backup=self.keep_backup)
            self._state = target

    @contextmanager
    def transaction(self) -> Iterator[BotState]:
        """Mutate and save state while holding the process-level lock."""

        with self._lock:
            if self._state is None:
                self._state = self.load()
            yield self._state
            self.save(self._state)

    def append_equity(
        self,
        *,
        equity: float,
        now: datetime,
        realized_pnl: float = 0.0,
        unrealized_pnl: float = 0.0,
        sample_seconds: int = 60,
        retention_hours: int = 48,
    ) -> EquityPoint:
        """Append a sampled equity point and prune old history.

        Samples closer together than ``sample_seconds`` update the latest point
        instead of growing the file.  The current equity is also evaluated live
        by the risk manager, so a brief gap in history cannot hide a breach.
        """

        now = _ensure_utc(now)
        with self._lock:
            state = self.state
            point = EquityPoint(
                timestamp=now,
                equity=float(equity),
                realized_pnl=float(realized_pnl),
                unrealized_pnl=float(unrealized_pnl),
            )
            if state.equity_history:
                last = state.equity_history[-1]
                if (now - _ensure_utc(last.timestamp)).total_seconds() >= sample_seconds:
                    state.equity_history.append(point)
                # Do not overwrite the previous sample: it may be the rolling
                # peak that the drawdown kill-switch must measure against.
            else:
                state.equity_history.append(point)
            cutoff = now - timedelta(hours=retention_hours)
            state.equity_history = [
                item for item in state.equity_history if _ensure_utc(item.timestamp) >= cutoff
            ]
            state.last_equity = float(equity)
            return point

    def mark_candle_processed(self, symbol: str, candle_open: datetime) -> None:
        with self._lock:
            self.state.last_processed_candle[symbol] = _ensure_utc(candle_open)

    def last_processed(self, symbol: str) -> datetime | None:
        with self._lock:
            return self.state.last_processed_candle.get(symbol)

    # ------------------------------------------------------------ reconcile
    def reconcile(
        self,
        *,
        positions: list[PositionSnapshot],
        orders: list[OrderSnapshot],
        now: datetime | None = None,
    ) -> ReconcileReport:
        """Align tracked trades with actual exchange positions and orders.

        This mutates and saves state.  It does not itself place or cancel orders;
        it produces an explicit report for the executor/runtime to act on.
        """

        now = _ensure_utc(now or utc_now())
        with self._lock:
            state = self.state
            report = ReconcileReport()
            positions_by_symbol: dict[str, list[PositionSnapshot]] = {}
            for position in positions:
                if position.contracts > 0:
                    positions_by_symbol.setdefault(position.symbol, []).append(position)
            orders_by_symbol: dict[str, list[OrderSnapshot]] = {}
            for order in orders:
                if order.is_open:
                    orders_by_symbol.setdefault(order.symbol, []).append(order)

            referenced_order_ids: set[str] = set()
            tracked_symbols: set[str] = set()
            tracked_sides: set[tuple[str, str]] = set()

            for trade_id, trade in list(state.open_trades.items()):
                tracked_symbols.add(trade.symbol)
                tracked_sides.add((trade.symbol, trade.side))
                pos = _select_position(positions_by_symbol.get(trade.symbol, []), trade.side)
                if pos is None:
                    if trade.status == "pending_entry":
                        report.stale_pending_entries.append(trade_id)
                        trade.status = "aborted"
                        trade.close_reason = "stale_pending_entry_without_position"
                        trade.closed_at = now
                        trade.needs_review = True
                        _move_to_closed(state, trade_id)
                        continue
                    report.missing_positions.append(trade_id)
                    trade.status = "closed"
                    trade.close_reason = "reconciled_exchange_flat"
                    trade.closed_at = now
                    trade.needs_review = True
                    trade.notes.append("exchange position was already flat at startup; PnL unknown")
                    _move_to_closed(state, trade_id)
                    continue

                if trade.status == "pending_entry":
                    trade.status = "open"
                    trade.opened_at = trade.opened_at or now
                    if pos.entry_price > 0:
                        trade.entry_price = pos.entry_price

                actual_qty = float(pos.contracts)
                if actual_qty > 0 and abs(actual_qty - trade.remaining_qty) > 1e-9:
                    report.qty_adjustments.append(f"{trade_id}:{trade.remaining_qty}->{actual_qty}")
                    trade.remaining_qty = actual_qty
                    if not trade.tp1_hit and actual_qty < trade.qty:
                        trade.notes.append(
                            "exchange position is smaller than the original quantity; "
                            "possible missed partial close"
                        )
                        trade.needs_review = True

                symbol_orders = orders_by_symbol.get(trade.symbol, [])
                expected_stop = trade.breakeven_price if trade.tp1_hit else trade.stop_price
                protective_side = "buy" if trade.side == "short" else "sell"
                stop_candidates = [
                    order
                    for order in symbol_orders
                    if order.side.lower() == protective_side and order.reduce_only and order.is_stop
                ]
                kept_stop = _choose_order(
                    stop_candidates,
                    preferred_id=(trade.be_stop_order_id if trade.tp1_hit else trade.sl_order_id),
                    expected_price=expected_stop,
                )
                if kept_stop is None:
                    report.missing_stops.append(trade_id)
                    # A stop at the pre-TP1 level is dangerous after TP1: it
                    # would let the remaining half run back through entry.  The
                    # runtime cancels every other stop order it can see.
                    for duplicate in stop_candidates:
                        report.duplicate_stop_orders.append(duplicate.id)
                else:
                    if trade.tp1_hit:
                        trade.be_stop_order_id = kept_stop.id
                    else:
                        trade.sl_order_id = kept_stop.id
                    referenced_order_ids.add(kept_stop.id)
                    for duplicate in stop_candidates:
                        if duplicate.id != kept_stop.id:
                            report.duplicate_stop_orders.append(duplicate.id)

                limit_exits = [
                    order
                    for order in symbol_orders
                    if order.side.lower() == protective_side
                    and order.reduce_only
                    and not order.is_stop
                    and order.type.lower() in ("limit", "take_profit", "takeprofit")
                ]
                if not trade.tp1_hit:
                    tp1 = _choose_order(
                        limit_exits,
                        preferred_id=trade.tp1_order_id,
                        expected_price=trade.tp1_price,
                    )
                    if tp1 is None:
                        report.missing_tp1.append(trade_id)
                    else:
                        trade.tp1_order_id = tp1.id
                        referenced_order_ids.add(tp1.id)
                tp2 = _choose_order(
                    limit_exits,
                    preferred_id=trade.tp2_order_id,
                    expected_price=trade.tp2_price,
                    exclude_ids={trade.tp1_order_id} if trade.tp1_order_id else set(),
                )
                if tp2 is None:
                    report.missing_tp2.append(trade_id)
                else:
                    trade.tp2_order_id = tp2.id
                    referenced_order_ids.add(tp2.id)

            for symbol, symbol_positions in positions_by_symbol.items():
                for position in symbol_positions:
                    side = position.side.lower()
                    if (symbol, side) in tracked_sides:
                        continue
                    if not side and symbol in tracked_symbols:
                        continue
                    report.orphan_positions.append(position)

            for order in orders:
                if not order.is_open or not order.client_order_id:
                    continue
                if not order.client_order_id.startswith(BOT_CLIENT_ORDER_PREFIX):
                    continue
                if order.id in referenced_order_ids:
                    continue
                if any(
                    order.id
                    in (
                        trade.sl_order_id,
                        trade.tp1_order_id,
                        trade.tp2_order_id,
                        trade.be_stop_order_id,
                    )
                    for trade in state.open_trades.values()
                ):
                    continue
                report.unknown_bot_orders.append(order.id)

            # A tracked trade whose exchange position is already flat has been
            # safely closed in state; it needs review but does not block the bot.
            # Only an untracked *live* position requires an operator decision.
            report.needs_operator_action = bool(report.orphan_positions)
            if report.needs_operator_action:
                state.reconcile_required = True
                state.reconcile_notes = [
                    *state.reconcile_notes[-19:],
                    f"reconcile at {now.isoformat()}: {json.dumps(report.summary(), default=str)}",
                ]
            else:
                state.reconcile_required = False
            self.save(state)
            return report

    def reset(self) -> None:
        with self._lock:
            self._state = BotState()
            self.save(self._state)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, payload: str, *, keep_backup: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if keep_backup and path.exists():
        backup = path.with_suffix(path.suffix + ".bak")
        try:
            shutil.copy2(path, backup)
        except OSError:
            # A failed backup must not prevent the atomic primary write.
            pass

    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass


def _read_state(path: Path) -> BotState:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("state root must be a JSON object")
    return BotState.model_validate(raw)


def _select_position(
    positions: list[PositionSnapshot], side: str = "short"
) -> PositionSnapshot | None:
    if not positions:
        return None
    matching = [position for position in positions if position.side.lower() == side.lower()]
    if matching:
        return matching[0]
    # Some older snapshots did not carry a side; only then fall back to the
    # first position. A known opposite-side position is not a match.
    return positions[0] if not positions[0].side else None


def _choose_order(
    candidates: list[OrderSnapshot],
    *,
    preferred_id: str | None,
    expected_price: float,
    exclude_ids: set[str] | None = None,
) -> OrderSnapshot | None:
    exclude = exclude_ids or set()
    for candidate in candidates:
        if candidate.id == preferred_id and candidate.id not in exclude:
            return candidate
    for candidate in candidates:
        if candidate.id in exclude:
            continue
        if candidate.price_matches(expected_price):
            return candidate
    # If exactly one candidate exists and the exchange omitted its trigger
    # price, adopting it is safer than creating a duplicate stop.  When multiple
    # candidates exist, an unverified one is never chosen.
    remaining = [c for c in candidates if c.id not in exclude]
    if len(remaining) == 1 and remaining[0].price is None and remaining[0].stop_price is None:
        return remaining[0]
    return None


def _move_to_closed(state: BotState, trade_id: str) -> None:
    trade = state.open_trades.pop(trade_id, None)
    if trade is not None:
        state.closed_trades.append(trade)


def _ensure_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
