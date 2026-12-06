from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from risk_manager import (
    MarketConstraints,
    RiskConfig,
    RiskManager,
    ceil_to_step,
    floor_to_step,
    normalized_stop_for_long,
    round_to_tick,
)

CONSTRAINTS = MarketConstraints(
    symbol="BTC/USDT:USDT",
    amount_step=0.001,
    price_step=0.1,
    min_amount=0.001,
    min_notional=5.0,
)


def manager() -> RiskManager:
    return RiskManager(RiskConfig())


def test_risk_based_size_is_exact_one_percent() -> None:
    result = manager().size_position(
        equity_usdt=1_000.0,
        entry_price=100.0,
        stop_price=101.0,
        constraints=CONSTRAINTS,
    )
    assert result.accepted
    assert result.risk_amount == pytest.approx(10.0)
    assert result.qty == pytest.approx(10.0)
    assert result.notional == pytest.approx(1_000.0)


def test_leverage_cap_reduces_notional_and_warns() -> None:
    result = manager().size_position(
        equity_usdt=1_000.0,
        entry_price=100.0,
        stop_price=100.1,
        constraints=CONSTRAINTS,
    )
    assert result.accepted
    assert result.capped_by_leverage
    assert result.notional <= 3_000.0 + 1e-9
    assert result.warnings


def test_rejects_nonpositive_stop_distance() -> None:
    result = manager().size_position(
        equity_usdt=1_000.0,
        entry_price=100.0,
        stop_price=100.0,
        constraints=CONSTRAINTS,
    )
    assert not result.accepted
    assert "stop distance" in (result.reason or "")


def test_rejects_below_minimum_quantity() -> None:
    result = manager().size_position(
        equity_usdt=10.0,
        entry_price=100.0,
        stop_price=101.0,
        constraints=MarketConstraints("X", 0.001, 0.1, min_amount=1.0, min_notional=0),
    )
    assert not result.accepted


def test_exit_plan_partial_and_breakeven() -> None:
    plan = manager().build_exit_plan(
        qty=10.0,
        entry_price=100.0,
        stop_price=101.0,
        constraints=CONSTRAINTS,
    )
    assert plan.tp1_price == pytest.approx(98.5)
    assert plan.tp2_price == pytest.approx(97.2)
    assert plan.tp1_qty == pytest.approx(5.0)
    assert plan.tp2_qty == pytest.approx(5.0)
    assert plan.breakeven_price < plan.entry_price
    assert plan.breakeven_price > plan.tp1_price


def test_long_size_and_exit_plan_are_mirror_image() -> None:
    sizing = manager().size_position(
        equity_usdt=1_000.0,
        entry_price=100.0,
        stop_price=99.0,
        constraints=CONSTRAINTS,
        side="long",
    )
    assert sizing.accepted
    assert sizing.risk_amount == pytest.approx(10.0)
    assert sizing.qty == pytest.approx(10.0)

    plan = manager().build_exit_plan(
        qty=10.0,
        entry_price=100.0,
        stop_price=99.0,
        constraints=CONSTRAINTS,
        side="long",
    )
    assert plan.side == "long"
    assert plan.tp1_price == pytest.approx(101.5)
    assert plan.tp2_price == pytest.approx(102.8)
    assert plan.stop_price < plan.entry_price < plan.tp1_price < plan.tp2_price
    assert plan.breakeven_price > plan.entry_price
    assert plan.breakeven_price < plan.tp1_price
    assert normalized_stop_for_long(99.04, 0.1) == pytest.approx(99.0)


def test_long_rejects_stop_above_entry() -> None:
    result = manager().size_position(
        equity_usdt=1_000.0,
        entry_price=100.0,
        stop_price=101.0,
        constraints=CONSTRAINTS,
        side="long",
    )
    assert not result.accepted
    assert "long" in (result.reason or "")


def test_precision_helpers_never_increase_short_stop() -> None:
    assert floor_to_step(1.239, 0.01) == pytest.approx(1.23)
    assert ceil_to_step(1.231, 0.01) == pytest.approx(1.24)
    assert round_to_tick(1.234, 0.01) == pytest.approx(1.23)
    assert round_to_tick(1.235, 0.01) == pytest.approx(1.24)


def test_rolling_drawdown_trigger_and_recovery() -> None:
    risk = manager()
    now = datetime(2024, 1, 2, tzinfo=UTC)
    history = [
        (now - timedelta(hours=20), 1_000.0),
        (now - timedelta(hours=2), 1_020.0),
    ]
    breach = risk.evaluate_daily_drawdown(equity_now=850.0, equity_history=history, now=now)
    assert breach.triggered
    assert breach.drawdown_pct == pytest.approx(850 / 1020 - 1)

    okay = risk.evaluate_daily_drawdown(equity_now=1_000.0, equity_history=history, now=now)
    assert not okay.triggered


def test_default_daily_drawdown_limit_is_fifteen_percent() -> None:
    assert RiskConfig().daily_drawdown_limit == pytest.approx(0.15)
    # The validation cap must permit at least 0.25 as requested.
    assert RiskConfig(daily_drawdown_limit=0.25).daily_drawdown_limit == pytest.approx(0.25)


def test_gates_block_kill_switch_and_concurrency() -> None:
    risk = manager()
    now = datetime(2024, 1, 2, tzinfo=UTC)
    kill = risk.evaluate_gates(
        now=now,
        open_positions=0,
        kill_switch_until=now + timedelta(hours=1),
        cooldown_until=None,
    )
    assert not kill.allowed and kill.kill_switch_active

    maxed = risk.evaluate_gates(
        now=now,
        open_positions=2,
        kill_switch_until=None,
        cooldown_until=None,
    )
    assert not maxed.allowed
    assert "maximum concurrent" in maxed.reason


def test_consecutive_loss_cooldown() -> None:
    risk = manager()
    now = datetime(2024, 1, 2, tzinfo=UTC)
    update = risk.on_trade_closed(now=now, previous_consecutive_losses=2, is_stop_out_loss=True)
    assert update.consecutive_losses == 3
    assert update.cooldown_triggered
    assert update.cooldown_until == now + timedelta(hours=6)

    reset = risk.on_trade_closed(now=now, previous_consecutive_losses=2, is_stop_out_loss=False)
    assert reset.consecutive_losses == 0
    assert reset.cooldown_until is None
