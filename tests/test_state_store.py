from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from state_store import (
    ExitFill,
    OrderSnapshot,
    PositionSnapshot,
    StateCorruptionError,
    StateStore,
    Trade,
)


def make_trade() -> Trade:
    return Trade(
        id="t1",
        symbol="BTC/USDT:USDT",
        status="open",
        entry_price=99.3,
        qty=2.0,
        remaining_qty=2.0,
        initial_stop=101.5,
        stop_price=101.5,
        tp1_price=96.0,
        tp2_price=93.0,
        tp1_qty=1.0,
        tp2_qty=1.0,
        breakeven_price=99.15,
        stop_distance=2.2,
        entry_fee=0.04,
    )


def test_long_trade_pnl_and_excursions_are_direction_aware() -> None:
    trade = Trade(
        id="long-1",
        symbol="ETH/USDT:USDT",
        side="long",
        status="open",
        entry_price=100.0,
        qty=2.0,
        remaining_qty=1.0,
        initial_stop=99.0,
        stop_price=99.0,
        stop_distance=1.0,
        entry_fee=0.05,
    )
    trade.add_exit(ExitFill(price=102.0, qty=1.0, fee=0.02, reason="tp1", reference_price=102.0))
    assert trade.realized_pnl == pytest.approx(1.93)
    trade.observe_price(103.0)
    trade.observe_price(98.5)
    assert trade.mfe_price == pytest.approx(103.0)
    assert trade.mae_price == pytest.approx(98.5)
    assert trade.mfe_r == pytest.approx(3.0)
    assert trade.mae_r == pytest.approx(1.5)


def stop(order_id: str, price: float, status: str = "open") -> OrderSnapshot:
    return OrderSnapshot(
        id=order_id,
        symbol="BTC/USDT:USDT",
        side="buy",
        type="stop",
        amount=2.0,
        filled=0.0,
        remaining=2.0,
        price=None,
        stop_price=price,
        status=status,
        reduce_only=True,
    )


def limit(order_id: str, price: float, status: str = "open") -> OrderSnapshot:
    return OrderSnapshot(
        id=order_id,
        symbol="BTC/USDT:USDT",
        side="buy",
        type="limit",
        amount=1.0,
        filled=0.0,
        remaining=1.0,
        price=price,
        stop_price=None,
        status=status,
        reduce_only=True,
    )


def test_atomic_round_trip_and_backup_recovery(tmp_path) -> None:
    path = tmp_path / "state.json"
    store = StateStore(path)
    state = store.load()
    state.funnel.record_outcome("signal", symbol="BTC/USDT:USDT")
    state.reconcile_notes = ["first"]
    store.save(state)
    state.reconcile_notes = ["second"]
    store.save(state)

    branch = json.loads(path.read_text(encoding="utf-8"))
    assert branch["reconcile_notes"] == ["second"]
    assert path.with_suffix(".json.bak").exists()
    assert not list(tmp_path.glob("*.tmp"))

    path.write_text("{not-json", encoding="utf-8")
    recovered = StateStore(path).load()
    assert recovered.reconcile_notes[0] == "first"
    assert any("recovered" in note for note in recovered.reconcile_notes)
    assert recovered.reconcile_required
    assert recovered.funnel.signals == 1


def test_corrupt_primary_and_backup_is_fatal(tmp_path) -> None:
    path = tmp_path / "state.json"
    path.write_text("{bad", encoding="utf-8")
    path.with_suffix(".json.bak").write_text("{also-bad", encoding="utf-8")
    with pytest.raises(StateCorruptionError):
        StateStore(path).load()


def test_reconcile_adopts_existing_bracket_and_flags_duplicate(tmp_path) -> None:
    store = StateStore(tmp_path / "state.json")
    state = store.load()
    state.open_trades["t1"] = make_trade()
    store.save(state)

    report = store.reconcile(
        positions=[PositionSnapshot("BTC/USDT:USDT", "short", 2.0, 99.3, 97.0, 4.6)],
        orders=[
            stop("sl1", 101.5),
            stop("sl2", 101.5),
            limit("tp1", 96.0),
            limit("tp2", 93.0),
        ],
        now=datetime(2024, 1, 1, tzinfo=UTC),
    )
    trade = store.state.open_trades["t1"]
    assert trade.sl_order_id == "sl1"
    assert trade.tp1_order_id == "tp1"
    assert trade.tp2_order_id == "tp2"
    assert "sl2" in report.duplicate_stop_orders
    assert not report.needs_operator_action


def test_reconcile_long_adopts_sell_side_bracket(tmp_path) -> None:
    store = StateStore(tmp_path / "state.json")
    state = store.load()
    state.open_trades["long-1"] = Trade(
        id="long-1",
        symbol="ETH/USDT:USDT",
        side="long",
        status="open",
        entry_price=100.0,
        qty=2.0,
        remaining_qty=2.0,
        initial_stop=99.0,
        stop_price=99.0,
        tp1_price=101.5,
        tp2_price=102.8,
        tp1_qty=1.0,
        tp2_qty=1.0,
        breakeven_price=100.2,
        stop_distance=1.0,
    )
    store.save(state)

    def sell_order(order_id, order_type, price, stop_price=None):
        return OrderSnapshot(
            id=order_id,
            symbol="ETH/USDT:USDT",
            side="sell",
            type=order_type,
            amount=1.0,
            filled=0.0,
            remaining=1.0,
            price=price,
            stop_price=stop_price,
            status="open",
            reduce_only=True,
        )

    report = store.reconcile(
        positions=[PositionSnapshot("ETH/USDT:USDT", "long", 2.0, 100.0, 101.0)],
        orders=[
            sell_order("long-sl", "stop", None, 99.0),
            sell_order("long-tp1", "limit", 101.5),
            sell_order("long-tp2", "limit", 102.8),
        ],
        now=datetime(2024, 1, 1, tzinfo=UTC),
    )
    trade = store.state.open_trades["long-1"]
    assert trade.sl_order_id == "long-sl"
    assert trade.tp1_order_id == "long-tp1"
    assert trade.tp2_order_id == "long-tp2"
    assert not report.orphan_positions
    assert not report.needs_operator_action


def test_reconcile_after_tp1_prefers_breakeven_stop(tmp_path) -> None:
    store = StateStore(tmp_path / "state.json")
    state = store.load()
    trade = make_trade()
    trade.tp1_hit = True
    trade.remaining_qty = 1.0
    trade.qty = 2.0
    state.open_trades["t1"] = trade
    store.save(state)

    report = store.reconcile(
        positions=[PositionSnapshot("BTC/USDT:USDT", "short", 1.0, 99.3, 97.0)],
        orders=[
            stop("old-sl", 101.5),
            stop("be-sl", 99.15),
            limit("tp2", 93.0),
        ],
    )
    trade = store.state.open_trades["t1"]
    assert trade.be_stop_order_id == "be-sl"
    assert "old-sl" in report.duplicate_stop_orders
    assert "t1" not in report.missing_stops


def test_reconcile_missing_position_marks_review(tmp_path) -> None:
    store = StateStore(tmp_path / "state.json")
    state = store.load()
    state.open_trades["t1"] = make_trade()
    store.save(state)
    report = store.reconcile(
        positions=[],
        orders=[],
        now=datetime(2024, 1, 1, tzinfo=UTC),
    )
    assert "t1" in report.missing_positions
    assert "t1" not in store.state.open_trades
    assert store.state.closed_trades[-1].needs_review
    # The position is flat, so this is safe to continue after recording review.
    assert not store.state.reconcile_required


def test_reconcile_orphan_position(tmp_path) -> None:
    store = StateStore(tmp_path / "state.json")
    store.load()
    report = store.reconcile(
        positions=[PositionSnapshot("ETH/USDT:USDT", "short", 3.0, 2_000.0)],
        orders=[],
    )
    assert [position.symbol for position in report.orphan_positions] == ["ETH/USDT:USDT"]
    assert report.needs_operator_action


def test_equity_sampling_preserves_the_peak(tmp_path) -> None:
    store = StateStore(tmp_path / "state.json")
    store.load()
    first = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    store.append_equity(equity=1_000.0, now=first, sample_seconds=60)
    store.append_equity(
        equity=970.0,
        now=first + timedelta(seconds=10),
        sample_seconds=60,
    )
    assert len(store.state.equity_history) == 1
    assert store.state.equity_history[0].equity == 1_000.0
    assert store.state.last_equity == 970.0


def test_trade_pnl_includes_fees() -> None:
    trade = make_trade()
    trade.add_exit(ExitFill(price=96.0, qty=1.0, fee=0.0192, reason="tp1"))
    trade.add_exit(ExitFill(price=93.0, qty=1.0, fee=0.0186, reason="take_profit_2"))
    expected_gross = (99.3 - 96.0) + (99.3 - 93.0)
    assert trade.gross_pnl == pytest.approx(expected_gross)
    assert trade.realized_pnl == pytest.approx(expected_gross - trade.entry_fee - 0.0192 - 0.0186)
    assert trade.remaining_qty == 0
    assert trade.r_multiple == pytest.approx(trade.realized_pnl / (2.0 * 2.2))
