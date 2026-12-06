from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from config import Settings
from reporter import (
    ReportData,
    _trade_narrative,
    analyze_trade,
    build_backtest_dir_report,
    build_backtest_report,
    build_live_report,
    classify_trade,
    generate_report,
    parse_since,
    read_jsonl_events,
)
from state_store import EquityPoint, ExitFill, StateStore, Trade
from telemetry import FunnelCounters, funnel_from_events


def make_trade(
    *,
    trade_id: str = "t1",
    reason: str = "stop_loss",
    tp1_hit: bool = False,
    symbol: str = "BTC/USDT:USDT",
    entry_was_maker: bool = True,
) -> Trade:
    opened = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
    trade = Trade(
        id=trade_id,
        symbol=symbol,
        status="closed",
        close_reason=reason,
        opened_at=opened,
        closed_at=opened + timedelta(minutes=30),
        signal_entry_reference=100.0,
        swing_high=101.0,
        sweep_high=101.7,
        sweep_low=98.5,
        atr=0.5,
        upper_wick=1.2,
        body=0.2,
        wick_body_ratio=6.0,
        confirmation_mode="volume_bearish",
        sweep_volume_ratio=1.8,
        confirmation_volume_ratio=1.2,
        entry_price=100.0,
        entry_fee=0.02,
        entry_was_maker=entry_was_maker,
        entry_slippage_cost=0.0,
        qty=10.0,
        remaining_qty=0.0,
        initial_stop=101.0,
        stop_price=101.0,
        tp1_price=98.5,
        tp2_price=97.2,
        tp1_qty=5.0,
        tp2_qty=5.0,
        breakeven_price=99.85,
        tp1_hit=tp1_hit,
        mae_r=0.3,
        mfe_r=1.2,
    )
    if not tp1_hit:
        trade.add_exit(
            ExitFill(
                price=101.0,
                qty=10.0,
                fee=0.055,
                reason="stop_loss",
                timestamp=opened + timedelta(minutes=10),
                fee_kind="taker",
                slippage_cost=0.2,
                reference_price=100.98,
            )
        )
        return trade

    trade.add_exit(
        ExitFill(
            price=98.5,
            qty=5.0,
            fee=0.00985,
            reason="tp1",
            timestamp=opened + timedelta(minutes=8),
            fee_kind="maker",
        )
    )
    if reason == "take_profit_2":
        final_reason = "take_profit_2"
        final_price = 97.2
        fee_kind = "maker"
    elif reason == "daily_kill_switch":
        final_reason = "daily_kill_switch"
        final_price = 99.85
        fee_kind = "taker"
    else:
        final_reason = "breakeven_stop"
        final_price = 99.85
        fee_kind = "taker"
    trade.add_exit(
        ExitFill(
            price=final_price,
            qty=5.0,
            fee=0.019,
            reason=final_reason,
            timestamp=opened + timedelta(minutes=30),
            fee_kind=fee_kind,
            slippage_cost=0.1 if final_reason == "breakeven_stop" else 0.0,
            reference_price=final_price,
        )
    )
    trade.close_reason = reason
    return trade


def test_funnel_aggregation_and_conversion() -> None:
    funnel = FunnelCounters()
    funnel.record_outcome("rejected_htf", symbol="BTC/USDT:USDT")
    funnel.record_outcome("rejected_htf", symbol="BTC/USDT:USDT")
    funnel.record_outcome("no_swing", symbol="ETH/USDT:USDT")
    funnel.record_outcome("failed_suppression", symbol="ETH/USDT:USDT")
    funnel.record_outcome("failed_confirmation", symbol="SOL/USDT:USDT")
    funnel.record_outcome("signal", symbol="SOL/USDT:USDT")
    funnel.record_block("max_positions", symbol="SOL/USDT:USDT")
    funnel.record_block("cooldown", symbol="SOL/USDT:USDT")
    funnel.record_limit_timeout(symbol="BTC/USDT:USDT")
    funnel.record_entry(used_market=False, symbol="SOL/USDT:USDT")
    funnel.record_entry(used_market=True, symbol="BTC/USDT:USDT")

    assert funnel.candles_evaluated == 6
    assert funnel.rejected_htf == 2
    assert funnel.no_swing == 1
    assert funnel.failed_suppression == 1
    assert funnel.failed_confirmation == 1
    assert funnel.signals == 1
    assert funnel.blocked_max_positions == 1
    assert funnel.blocked_cooldown == 1
    assert funnel.limit_timeouts == 1
    assert funnel.entries == 2
    assert funnel.maker_entries == 1
    assert funnel.market_fallbacks == 1
    assert funnel.conversion_rates()["entry_rate_pct"] == 200.0

    merged = FunnelCounters().merge(funnel)
    assert merged.entries == 2


def test_exit_classification() -> None:
    assert classify_trade(make_trade(reason="stop_loss")) == "Full Stop-Out"
    assert (
        classify_trade(make_trade(reason="breakeven_stop", tp1_hit=True)) == "TP1 + Breakeven Stop"
    )
    assert (
        classify_trade(make_trade(reason="take_profit_2", tp1_hit=True)) == "TP1 + TP2 Full Target"
    )
    assert (
        classify_trade(make_trade(reason="daily_kill_switch", tp1_hit=True))
        == "Kill-Switch/Manual Exit"
    )


def test_fee_and_slippage_attribution() -> None:
    trade = make_trade(reason="take_profit_2", tp1_hit=True)
    result = analyze_trade(trade, initial_equity=1_000.0)
    # entry maker fee 0.02 + tp1 0.00985 + tp2 0.019
    assert result.maker_fees == pytest.approx(0.04885)
    assert result.taker_fees == pytest.approx(0.0)
    assert result.total_fees == pytest.approx(0.04885)
    assert result.gross_pnl == pytest.approx(21.5)
    assert result.net_pnl == pytest.approx(21.45115)
    assert result.slippage_cost == pytest.approx(0.0)
    assert result.classification == "TP1 + TP2 Full Target"
    assert result.mfe_r == pytest.approx(1.2)
    assert result.hold_seconds == pytest.approx(1_800)

    taker = analyze_trade(make_trade(), initial_equity=1_000.0)
    assert taker.maker_fees == pytest.approx(0.02)
    assert taker.taker_fees == pytest.approx(0.055)
    assert taker.slippage_cost == pytest.approx(0.2)
    assert taker.classification == "Full Stop-Out"
    assert taker.net_pnl < 0


def test_report_rendering_and_narrative(tmp_path) -> None:
    trade = make_trade(reason="take_profit_2", tp1_hit=True)
    points = [
        (datetime(2024, 1, 1, 12, 0, tzinfo=UTC), 1_000.0),
        (datetime(2024, 1, 1, 12, 30, tzinfo=UTC), 1_021.45),
    ]
    data = ReportData(
        mode="backtest",
        source="unit_test",
        generated_at=datetime(2024, 1, 2, tzinfo=UTC),
        period_start=points[0][0],
        period_end=points[-1][0],
        initial_equity=1_000.0,
        final_equity=1_021.45,
        trades=[trade],
        equity_points=points,
        funnel=FunnelCounters(signals=1, entries=1, maker_entries=1),
        symbols=["BTC/USDT:USDT"],
    )
    artifacts = generate_report(data, tmp_path)

    assert artifacts.markdown_path.exists()
    assert artifacts.json_path.exists()
    assert artifacts.digest_path.exists()
    assert "TP1 + TP2 Full Target" in artifacts.markdown_path.read_text()
    assert "Chronological trade narrative" in artifacts.markdown_path.read_text()
    assert "Setup." in artifacts.markdown_path.read_text()
    assert len(artifacts.digest) < 2_000
    payload = json.loads(artifacts.json_path.read_text())
    assert payload["overall"]["net_pnl"] == pytest.approx(21.45115)
    assert payload["trades"][0]["narrative"]
    assert payload["exit_classification"]["TP1 + TP2 Full Target"]["count"] == 1


def test_live_report_from_state(tmp_path) -> None:
    state_path = tmp_path / "state.json"
    log_path = tmp_path / "bot.jsonl"
    settings = Settings(
        trading_mode="backtest",
        state_file=state_path,
        log_file=log_path,
        report_dir=tmp_path / "reports",
        _env_file=None,
    )
    store = StateStore(state_path)
    state = store.load()
    state.closed_trades.append(make_trade())
    state.funnel.record_outcome("signal", symbol="BTC/USDT:USDT")
    state.funnel.record_entry(used_market=False, symbol="BTC/USDT:USDT")
    state.equity_history.append(
        EquityPoint(timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=UTC), equity=1_000.0)
    )
    store.save(state)

    report = build_live_report(settings, mode="demo")
    assert report.mode == "demo"
    assert report.trades
    assert report.funnel.entries == 1
    assert report.initial_equity == pytest.approx(1_000.0)

    artifacts = generate_report(report, tmp_path / "reports")
    assert artifacts.json_path.exists()


def test_event_log_funnel_and_since(tmp_path) -> None:
    log = tmp_path / "bot.jsonl"
    now = datetime.now(UTC)
    lines = [
        {
            "ts": (now - timedelta(hours=1)).isoformat(),
            "event": "signal_evaluated",
            "symbol": "BTC/USDT:USDT",
            "outcome": "signal",
        },
        {
            "ts": (now - timedelta(minutes=50)).isoformat(),
            "event": "entry_blocked",
            "symbol": "BTC/USDT:USDT",
            "reason": "max_positions",
        },
        {
            "ts": (now - timedelta(minutes=40)).isoformat(),
            "event": "limit_timeout",
            "symbol": "BTC/USDT:USDT",
        },
        {
            "ts": (now - timedelta(minutes=30)).isoformat(),
            "event": "entry",
            "symbol": "BTC/USDT:USDT",
            "used_market": True,
        },
    ]
    log.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    events = read_jsonl_events(log, since=now - timedelta(hours=2))
    funnel = funnel_from_events(events)
    assert funnel.candles_evaluated == 1
    assert funnel.signals == 1
    assert funnel.blocked_max_positions == 1
    assert funnel.limit_timeouts == 1
    assert funnel.market_fallbacks == 1


def test_backtest_dir_and_in_memory_reports(tmp_path) -> None:
    from backtest import Backtester
    from tests.synthetic import make_frames

    frame, htf = make_frames(continuation=True)
    settings = Settings(trading_mode="backtest", _env_file=None)
    result = Backtester(
        settings=settings,
        frames={"BTC/USDT:USDT": {"15m": frame, "1h": htf}},
        symbols=["BTC/USDT:USDT"],
    ).run()
    result.output_dir = tmp_path / "bt"
    result.save()

    assert result.funnel.cycles > 0
    assert result.funnel.signals == 1
    assert result.funnel.entries == 1
    assert result.funnel.maker_entries == 1
    assert result.funnel.limit_timeouts == 0
    saved = build_backtest_dir_report(tmp_path / "bt")
    assert saved.trades
    assert saved.funnel.signals == 1
    in_memory = build_backtest_report(result, settings)
    assert in_memory.trades
    assert in_memory.initial_equity == pytest.approx(1_000.0)
    assert in_memory.period_end is not None


def test_long_trade_narrative_and_payload_are_side_aware() -> None:
    opened = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
    trade = Trade(
        id="long-1",
        symbol="ETH/USDT:USDT",
        side="long",
        status="closed",
        close_reason="take_profit_2",
        opened_at=opened,
        closed_at=opened + timedelta(minutes=30),
        signal_entry_reference=100.0,
        swing_low=99.0,
        sweep_low=98.8,
        sweep_high=100.5,
        atr=0.4,
        lower_wick=1.4,
        body=0.1,
        wick_body_ratio=14.0,
        close_position=0.82,
        confirmation_mode="break_high",
        sweep_volume_ratio=2.7,
        confirmation_volume_ratio=1.3,
        entry_price=100.7,
        entry_fee=0.02,
        qty=10.0,
        remaining_qty=0.0,
        initial_stop=98.6,
        stop_price=100.9,
        tp1_price=103.85,
        tp2_price=106.58,
        tp1_qty=5.0,
        tp2_qty=5.0,
        breakeven_price=100.9,
        tp1_hit=True,
    )
    trade.add_exit(
        ExitFill(
            price=106.58,
            qty=10.0,
            fee=0.05,
            reason="take_profit_2",
            timestamp=opened + timedelta(minutes=20),
            fee_kind="maker",
        )
    )
    item = analyze_trade(trade, initial_equity=10_000.0)
    item.narrative = _trade_narrative(item, 1)
    assert item.as_dict()["side"] == "long"
    assert "LONG" in item.narrative
    assert "Lower-wick/body ratio" in item.narrative
    assert "Sweep low 98.8" in item.narrative


def test_parse_since_forms() -> None:
    now = datetime(2024, 1, 10, tzinfo=UTC)
    assert parse_since("7d", now=now) == now - timedelta(days=7)
    assert parse_since("24h", now=now) == now - timedelta(hours=24)
    assert parse_since("2024-01-01T00:00:00Z", now=now) == datetime(2024, 1, 1, tzinfo=UTC)
