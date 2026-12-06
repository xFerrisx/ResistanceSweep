"""Position sizing, protective levels, and portfolio kill-switches.

The manager is exchange-agnostic.  The live executor supplies precision and
minimum-order constraints from the ccxt market metadata; the backtester supplies
equivalent synthetic constraints.  Sizing therefore uses the exact same rules in
both environments.

All exchange quantities are rounded **down** to the amount step so a calculation
can never silently exceed the configured risk budget.  A trade that cannot be
split into two exchange-valid partial take-profits is rejected rather than
silently changing the strategy.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP
from typing import Any, Literal

from config import Settings, decimal_from_float

Side = Literal["short", "long"]


class RiskError(ValueError):
    """Base class for invalid risk inputs."""


# ---------------------------------------------------------------------------
# Exchange constraints and quantization
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MarketConstraints:
    """Exchange order constraints in ccxt unified units.

    For Bybit linear perpetuals the ccxt order amount is the base-asset quantity
    and the contract size is 1.  This class intentionally models that case.
    """

    symbol: str
    amount_step: float
    price_step: float
    min_amount: float = 0.0
    min_notional: float = 0.0

    def __post_init__(self) -> None:
        if self.amount_step <= 0 or self.price_step <= 0:
            raise RiskError("amount_step and price_step must be positive")
        if self.min_amount < 0 or self.min_notional < 0:
            raise RiskError("minimums cannot be negative")

    @classmethod
    def from_ccxt_market(cls, market: dict[str, Any]) -> MarketConstraints:
        """Build constraints from a ccxt market structure with safe fallbacks."""

        symbol = str(market.get("symbol") or "")
        precision = market.get("precision") or {}
        limits = market.get("limits") or {}
        amount_limit = limits.get("amount") or {}
        cost_limit = limits.get("cost") or {}

        amount_step = _precision_to_step(precision.get("amount"), default=0.001)
        price_step = _precision_to_step(precision.get("price"), default=0.01)
        min_amount = _positive_float(amount_limit.get("min"), default=0.0)
        min_notional = _positive_float(cost_limit.get("min"), default=0.0)
        return cls(
            symbol=symbol,
            amount_step=amount_step,
            price_step=price_step,
            min_amount=min_amount,
            min_notional=min_notional,
        )


def _precision_to_step(value: Any, *, default: float) -> float:
    """Interpret ccxt ``precision`` as either a step size or decimal count."""

    if value is None:
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if numeric <= 0:
        return default
    if numeric < 1:
        return numeric
    if float(numeric).is_integer():
        # TICK_SIZE precision mode stores the actual increment; DECIMAL_PLACES
        # stores an integer number of decimals.  Small contract increments are
        # usually < 1, so an integer here is most safely treated as decimals.
        return 10.0 ** (-int(numeric))
    return numeric


def _positive_float(value: Any, *, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if numeric > 0 else default


def floor_to_step(value: float, step: float) -> float:
    """Round a quantity down to an exchange step/contract increment."""

    if step <= 0:
        raise RiskError("step must be positive")
    units = (decimal_from_float(value) / decimal_from_float(step)).to_integral_value(
        rounding=ROUND_DOWN
    )
    return float(units * decimal_from_float(step))


def ceil_to_step(value: float, step: float) -> float:
    if step <= 0:
        raise RiskError("step must be positive")
    units = (decimal_from_float(value) / decimal_from_float(step)).to_integral_value(
        rounding=ROUND_CEILING
    )
    return float(units * decimal_from_float(step))


def round_to_tick(value: float, tick: float, *, rounding: str = "half_up") -> float:
    """Round a price to an exchange tick."""

    if tick <= 0:
        raise RiskError("tick must be positive")
    mode = {
        "half_up": ROUND_HALF_UP,
        "down": ROUND_DOWN,
        "up": ROUND_CEILING,
    }.get(rounding)
    if mode is None:
        raise RiskError(f"Unsupported rounding mode: {rounding}")
    units = (decimal_from_float(value) / decimal_from_float(tick)).to_integral_value(rounding=mode)
    return float(units * decimal_from_float(tick))


def normalized_stop_for_short(stop_price: float, tick: float) -> float:
    """Round a short's stop upward so the exchange stop is never tighter."""

    return round_to_tick(stop_price, tick, rounding="up")


def normalized_stop_for_long(stop_price: float, tick: float) -> float:
    """Round a long's stop downward so the exchange stop is never tighter."""

    return round_to_tick(stop_price, tick, rounding="down")


def normalized_stop_for_side(stop_price: float, tick: float, side: Side) -> float:
    return (
        normalized_stop_for_short(stop_price, tick)
        if side == "short"
        else normalized_stop_for_long(stop_price, tick)
    )


# ---------------------------------------------------------------------------
# Sizing and exits
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PositionSize:
    accepted: bool
    qty: float = 0.0
    notional: float = 0.0
    risk_amount: float = 0.0
    risk_pct: float = 0.0
    stop_distance: float = 0.0
    capped_by_leverage: bool = False
    warnings: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ExitPlan:
    qty: float
    entry_price: float
    stop_price: float
    stop_distance: float
    tp1_price: float
    tp2_price: float
    tp1_qty: float
    tp2_qty: float
    breakeven_price: float
    risk_amount: float
    side: Side = "short"


@dataclass(frozen=True, slots=True)
class RiskConfig:
    risk_per_trade: float = 0.01
    max_leverage: int = 3
    max_concurrent_positions: int = 2
    tp1_r_multiple: float = 1.5
    tp2_r_multiple: float = 2.8
    tp1_fraction: float = 0.5
    breakeven_fee_buffer_pct: float = 0.0015
    daily_drawdown_limit: float = 0.15
    daily_drawdown_window_hours: int = 24
    daily_drawdown_halt_hours: int = 24
    daily_drawdown_close_positions: bool = True
    max_consecutive_losses: int = 3
    loss_cooldown_hours: int = 6
    maker_fee: float = 0.0002
    taker_fee: float = 0.00055

    @classmethod
    def from_settings(cls, settings: Settings) -> RiskConfig:
        return cls(
            risk_per_trade=settings.risk_per_trade,
            max_leverage=settings.max_leverage,
            max_concurrent_positions=settings.max_concurrent_positions,
            tp1_r_multiple=settings.tp1_r_multiple,
            tp2_r_multiple=settings.tp2_r_multiple,
            tp1_fraction=settings.tp1_fraction,
            breakeven_fee_buffer_pct=settings.breakeven_fee_buffer_pct,
            daily_drawdown_limit=settings.daily_drawdown_limit,
            daily_drawdown_window_hours=settings.daily_drawdown_window_hours,
            daily_drawdown_halt_hours=settings.daily_drawdown_halt_hours,
            daily_drawdown_close_positions=settings.daily_drawdown_close_positions,
            max_consecutive_losses=settings.max_consecutive_losses,
            loss_cooldown_hours=settings.loss_cooldown_hours,
            maker_fee=settings.backtest_maker_fee,
            taker_fee=settings.backtest_taker_fee,
        )

    def __post_init__(self) -> None:
        if not 0 < self.risk_per_trade <= 0.5:
            raise RiskError("risk_per_trade must be in (0, 0.5]")
        if not 1 <= self.max_leverage <= 3:
            raise RiskError("max_leverage must be between 1 and 3")
        if self.max_concurrent_positions < 1:
            raise RiskError("max_concurrent_positions must be >= 1")
        if not 0 < self.tp1_r_multiple < self.tp2_r_multiple:
            raise RiskError("TP R-multiples must satisfy 0 < TP1 < TP2")
        if not 0 < self.tp1_fraction < 1:
            raise RiskError("tp1_fraction must be in (0, 1)")
        if not 0 < self.daily_drawdown_limit < 1:
            raise RiskError("daily_drawdown_limit must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class DrawdownResult:
    window_start: datetime
    starting_equity: float
    peak_equity: float
    current_equity: float
    drawdown_pct: float
    triggered: bool
    samples_used: int


@dataclass(frozen=True, slots=True)
class GateDecision:
    allowed: bool
    reason: str
    kill_switch_active: bool = False
    cooldown_active: bool = False
    kill_switch_until: datetime | None = None
    cooldown_until: datetime | None = None
    close_positions: bool = False


@dataclass(frozen=True, slots=True)
class LossUpdate:
    consecutive_losses: int
    cooldown_until: datetime | None
    cooldown_triggered: bool


class RiskManager:
    """Stateless risk calculations plus portfolio gate evaluation."""

    def __init__(self, config: RiskConfig):
        self.config = config

    # ------------------------------------------------------------- sizing
    def size_position(
        self,
        *,
        equity_usdt: float,
        entry_price: float,
        stop_price: float,
        constraints: MarketConstraints,
        side: Side = "short",
    ) -> PositionSize:
        """Size a short or long using fixed fractional risk and a leverage cap.

        ``equity_usdt`` is the available USDT balance used for risk. The
        notional cap is ``equity * max_leverage``. If the raw risk-based size
        exceeds that cap, quantity is reduced and a warning is returned.
        """

        warnings: list[str] = []
        if equity_usdt <= 0:
            return PositionSize(False, reason="available equity is zero")
        if entry_price <= 0 or stop_price <= 0:
            return PositionSize(False, reason="entry and stop prices must be positive")
        stop_distance = stop_price - entry_price if side == "short" else entry_price - stop_price
        if stop_distance <= 0:
            return PositionSize(False, reason=f"stop distance is not positive for a {side}")

        risk_budget = equity_usdt * self.config.risk_per_trade
        raw_qty = risk_budget / stop_distance
        max_notional = equity_usdt * self.config.max_leverage
        capped = False
        if raw_qty * entry_price > max_notional:
            raw_qty = max_notional / entry_price
            capped = True
            warnings.append(
                "risk-based quantity exceeded the leverage cap; notional and "
                "effective risk were reduced"
            )

        qty = floor_to_step(raw_qty, constraints.amount_step)
        if qty <= 0 or qty + constraints.amount_step * 1e-9 < constraints.min_amount:
            return PositionSize(
                False,
                stop_distance=stop_distance,
                warnings=tuple(warnings),
                reason=(f"quantity {qty} is below exchange minimum {constraints.min_amount}"),
            )

        notional = qty * entry_price
        if constraints.min_notional > 0 and notional + 1e-9 < constraints.min_notional:
            return PositionSize(
                False,
                qty=qty,
                notional=notional,
                stop_distance=stop_distance,
                warnings=tuple(warnings),
                reason=(
                    f"notional {notional:.8f} is below exchange minimum {constraints.min_notional}"
                ),
            )

        # TP1 and TP2 are both reduce-only orders.  Both legs must be valid
        # exchange orders, otherwise the partial-profit plan cannot be honored.
        tp1_qty = floor_to_step(qty * self.config.tp1_fraction, constraints.amount_step)
        tp2_qty = floor_to_step(qty - tp1_qty, constraints.amount_step)
        if tp1_qty <= 0 or tp2_qty <= 0:
            return PositionSize(
                False,
                qty=qty,
                notional=notional,
                stop_distance=stop_distance,
                warnings=tuple(warnings),
                reason="quantity is too small to split into two take-profit legs",
            )
        direction = -1.0 if side == "short" else 1.0
        tp1_estimate = entry_price + direction * self.config.tp1_r_multiple * stop_distance
        tp2_estimate = entry_price + direction * self.config.tp2_r_multiple * stop_distance
        for label, leg_qty, leg_price in (
            ("TP1", tp1_qty, tp1_estimate),
            ("TP2", tp2_qty, tp2_estimate),
        ):
            if leg_qty + 1e-9 < constraints.min_amount:
                return PositionSize(
                    False,
                    qty=qty,
                    notional=notional,
                    stop_distance=stop_distance,
                    warnings=tuple(warnings),
                    reason=f"{label} quantity is below exchange minimum",
                )
            # Reduce-only limit orders are validated by the exchange at their
            # own target price.
            if (
                constraints.min_notional > 0
                and leg_qty * leg_price + 1e-9 < constraints.min_notional
            ):
                return PositionSize(
                    False,
                    qty=qty,
                    notional=notional,
                    stop_distance=stop_distance,
                    warnings=tuple(warnings),
                    reason=f"{label} notional at target is below exchange minimum",
                )

        if qty * entry_price > max_notional * (1 + 1e-9):
            return PositionSize(
                False,
                qty=qty,
                notional=qty * entry_price,
                stop_distance=stop_distance,
                warnings=tuple(warnings),
                reason="rounded quantity breaches the leverage cap",
            )

        actual_risk = qty * stop_distance
        if actual_risk > risk_budget * (1 + 1e-9):
            return PositionSize(
                False,
                qty=qty,
                notional=notional,
                stop_distance=stop_distance,
                warnings=tuple(warnings),
                reason="rounded quantity breaches the risk budget",
            )

        return PositionSize(
            True,
            qty=qty,
            notional=notional,
            risk_amount=actual_risk,
            risk_pct=actual_risk / equity_usdt,
            stop_distance=stop_distance,
            capped_by_leverage=capped,
            warnings=tuple(warnings),
        )

    def build_exit_plan(
        self,
        *,
        qty: float,
        entry_price: float,
        stop_price: float,
        constraints: MarketConstraints,
        side: Side = "short",
    ) -> ExitPlan:
        """Calculate TP1/TP2, their quantities, and the breakeven stop."""

        if qty <= 0 or entry_price <= 0 or stop_price <= 0:
            raise RiskError("invalid entry, stop, or quantity")
        if side == "short" and stop_price <= entry_price:
            raise RiskError("invalid entry, stop, or quantity for a short")
        if side == "long" and stop_price >= entry_price:
            raise RiskError("invalid entry, stop, or quantity for a long")
        stop_distance = stop_price - entry_price if side == "short" else entry_price - stop_price
        tick = constraints.price_step
        direction = -1.0 if side == "short" else 1.0
        tp_rounding = "down" if side == "short" else "up"
        tp1_price = round_to_tick(
            entry_price + direction * self.config.tp1_r_multiple * stop_distance,
            tick,
            rounding=tp_rounding,
        )
        tp2_price = round_to_tick(
            entry_price + direction * self.config.tp2_r_multiple * stop_distance,
            tick,
            rounding=tp_rounding,
        )
        if tp1_price <= 0 or tp2_price <= 0:
            raise RiskError("calculated take-profit price is not positive")
        if side == "short":
            if not (tp2_price < tp1_price < entry_price < stop_price):
                raise RiskError("exit levels are not ordered correctly for a short")
        elif not (stop_price < entry_price < tp1_price < tp2_price):
            raise RiskError("exit levels are not ordered correctly for a long")

        tp1_qty = floor_to_step(qty * self.config.tp1_fraction, constraints.amount_step)
        tp2_qty = floor_to_step(qty - tp1_qty, constraints.amount_step)
        if tp1_qty <= 0 or tp2_qty <= 0:
            raise RiskError("quantity cannot be split into two valid take-profit legs")

        breakeven_rounding = "down" if side == "short" else "up"
        breakeven = round_to_tick(
            entry_price
            * (
                1.0 - self.config.breakeven_fee_buffer_pct
                if side == "short"
                else 1.0 + self.config.breakeven_fee_buffer_pct
            ),
            tick,
            rounding=breakeven_rounding,
        )
        if side == "short" and breakeven >= entry_price:
            breakeven = round_to_tick(entry_price - tick, tick, rounding="down")
        if side == "long" and breakeven <= entry_price:
            breakeven = round_to_tick(entry_price + tick, tick, rounding="up")
        if side == "short" and breakeven <= tp1_price:
            raise RiskError("breakeven stop would be below TP1")
        if side == "long" and breakeven >= tp1_price:
            raise RiskError("breakeven stop would be above TP1")

        return ExitPlan(
            qty=qty,
            entry_price=entry_price,
            stop_price=stop_price,
            stop_distance=stop_distance,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            tp1_qty=tp1_qty,
            tp2_qty=tp2_qty,
            breakeven_price=breakeven,
            risk_amount=qty * stop_distance,
            side=side,
        )

    # -------------------------------------------------------- kill-switches
    def evaluate_daily_drawdown(
        self,
        *,
        equity_now: float,
        equity_history: Iterable[tuple[datetime, float]],
        now: datetime,
    ) -> DrawdownResult:
        """Calculate the rolling-window drawdown from the peak equity.

        Exchange equity includes both realized and unrealized PnL, so this is
        precisely the strategy's rolling 24-hour realized + unrealized measure.
        The window start is the oldest retained sample; the denominator is the
        peak equity observed in that window (including the current equity).
        """

        if equity_now <= 0:
            raise RiskError("equity_now must be positive")
        now = _aware_utc(now)
        window_start = now - timedelta(hours=self.config.daily_drawdown_window_hours)
        points: list[tuple[datetime, float]] = []
        for timestamp, equity in equity_history:
            ts = _aware_utc(timestamp)
            if window_start <= ts <= now and equity > 0:
                points.append((ts, float(equity)))
        points.sort(key=lambda item: item[0])
        points.append((now, float(equity_now)))

        starting_equity = points[0][1]
        peak_equity = max(point[1] for point in points)
        drawdown_pct = (float(equity_now) / peak_equity) - 1.0
        triggered = drawdown_pct <= -self.config.daily_drawdown_limit
        return DrawdownResult(
            window_start=window_start,
            starting_equity=starting_equity,
            peak_equity=peak_equity,
            current_equity=float(equity_now),
            drawdown_pct=drawdown_pct,
            triggered=triggered,
            samples_used=len(points),
        )

    def evaluate_gates(
        self,
        *,
        now: datetime,
        open_positions: int,
        kill_switch_until: datetime | None,
        cooldown_until: datetime | None,
        reconcile_required: bool = False,
        drawdown_triggered: bool = False,
        drawdown_close_positions: bool | None = None,
    ) -> GateDecision:
        """Combine all entry blockers into one deterministic decision."""

        now = _aware_utc(now)
        kill_until = _aware_utc(kill_switch_until) if kill_switch_until else None
        cool_until = _aware_utc(cooldown_until) if cooldown_until else None
        close_positions = (
            self.config.daily_drawdown_close_positions
            if drawdown_close_positions is None
            else drawdown_close_positions
        )

        if kill_until and now < kill_until:
            return GateDecision(
                False,
                "daily drawdown kill-switch is active",
                kill_switch_active=True,
                kill_switch_until=kill_until,
                close_positions=bool(drawdown_triggered and close_positions),
            )
        if drawdown_triggered:
            return GateDecision(
                False,
                "daily drawdown limit reached",
                kill_switch_active=True,
                kill_switch_until=now + timedelta(hours=self.config.daily_drawdown_halt_hours),
                close_positions=close_positions,
            )
        if cool_until and now < cool_until:
            return GateDecision(
                False,
                "consecutive-loss cooldown is active",
                cooldown_active=True,
                cooldown_until=cool_until,
            )
        if reconcile_required:
            return GateDecision(False, "startup reconciliation requires operator action")
        if open_positions >= self.config.max_concurrent_positions:
            return GateDecision(
                False,
                f"maximum concurrent positions reached ({self.config.max_concurrent_positions})",
            )
        return GateDecision(True, "ok")

    def on_trade_closed(
        self,
        *,
        now: datetime,
        previous_consecutive_losses: int,
        is_stop_out_loss: bool,
    ) -> LossUpdate:
        """Update the consecutive stop-out counter and optional cooldown.

        Only a full structural stop-out counts as a loss for this rule.  A trade
        that paid for itself at breakeven after TP1 does not increment the
        counter.  ATP2 or breakeven outcome resets the streak.
        """

        now = _aware_utc(now)
        count = previous_consecutive_losses + 1 if is_stop_out_loss else 0
        cooldown_until: datetime | None = None
        triggered = False
        if count >= self.config.max_consecutive_losses:
            cooldown_until = now + timedelta(hours=self.config.loss_cooldown_hours)
            triggered = True
        return LossUpdate(
            consecutive_losses=count,
            cooldown_until=cooldown_until,
            cooldown_triggered=triggered,
        )

    def kill_switch_until(self, now: datetime) -> datetime:
        return _aware_utc(now) + timedelta(hours=self.config.daily_drawdown_halt_hours)


# ---------------------------------------------------------------------------
# Helpers used by the runtime and backtester
# ---------------------------------------------------------------------------


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def unrealized_pnl(
    *,
    entry_price: float,
    mark_price: float,
    qty: float,
    side: Side = "short",
) -> float:
    """Gross unrealized PnL for a short or long position (fees excluded)."""

    direction = 1.0 if side == "short" else -1.0
    return (entry_price - mark_price) * qty * direction


def unrealized_pnl_for_short(
    *,
    entry_price: float,
    mark_price: float,
    qty: float,
) -> float:
    """Backward-compatible short-only helper."""

    return unrealized_pnl(entry_price=entry_price, mark_price=mark_price, qty=qty, side="short")


def estimated_fee(
    *,
    price: float,
    qty: float,
    rate: float,
) -> float:
    return abs(price * qty) * rate


def realized_pnl_for_exits(
    *,
    entry_price: float,
    qty: float,
    entry_fee: float,
    exits: Sequence[tuple[float, float, float]],
    side: Side = "short",
) -> float:
    """Net PnL from ``(exit_price, qty, exit_fee)`` tuples."""

    direction = 1.0 if side == "short" else -1.0
    gross = sum(
        (entry_price - exit_price) * exit_qty * direction for exit_price, exit_qty, _ in exits
    )
    fees = entry_fee + sum(fee for _, _, fee in exits)
    return gross - fees


def r_multiple(net_pnl: float, initial_risk: float) -> float:
    if initial_risk <= 0:
        return 0.0
    return net_pnl / initial_risk


def risk_config_from_settings(settings: Settings) -> RiskConfig:
    return RiskConfig.from_settings(settings)
