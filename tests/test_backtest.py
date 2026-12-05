from __future__ import annotations

import json

import pandas as pd

from backtest import Backtester
from config import Settings
from tests.synthetic import make_frames


def settings() -> Settings:
    return Settings(trading_mode="backtest", _env_file=None)


def test_backtest_executes_partial_take_profits() -> None:
    frame, htf = make_frames(continuation=True)
    engine = Backtester(
        settings=settings(),
        frames={"BTC/USDT:USDT": {"15m": frame, "1h": htf}},
        symbols=["BTC/USDT:USDT"],
    )
    result = engine.run()

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.close_reason == "take_profit_2"
    assert trade.tp1_hit
    assert [fill.reason for fill in trade.exits] == ["tp1", "take_profit_2"]
    assert trade.realized_pnl > 0
    assert trade.opened_at is not None and trade.signal_time is not None
    assert trade.opened_at >= trade.signal_time
    assert result.metrics["trades"] == 1
    assert result.metrics["win_rate_pct"] == 100.0
    assert result.metrics["max_drawdown_pct"] >= 0
    assert result.metrics["expectancy_r"] > 0


def test_backtest_is_deterministic_and_saves_artifacts(tmp_path) -> None:
    frame, htf = make_frames(continuation=True)
    frames = {"BTC/USDT:USDT": {"15m": frame, "1h": htf}}
    first = Backtester(settings=settings(), frames=frames, symbols=["BTC/USDT:USDT"]).run()
    second = Backtester(settings=settings(), frames=frames, symbols=["BTC/USDT:USDT"]).run()
    assert first.metrics == second.metrics

    first.output_dir = tmp_path / "run"
    first.save()
    assert (tmp_path / "run" / "metrics.json").exists()
    assert (tmp_path / "run" / "trades.csv").exists()
    assert (tmp_path / "run" / "equity_curve.csv").exists()
    loaded = json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))
    assert loaded["trades"] == 1


def test_portfolio_respects_two_position_cap() -> None:
    frame, htf = make_frames(continuation=True)
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
    frames = {symbol: {"15m": frame, "1h": htf} for symbol in symbols}
    result = Backtester(settings=settings(), frames=frames, symbols=symbols).run()
    assert len(result.trades) <= 2
    assert int(result.equity_curve["open_positions"].max()) <= 2


def test_no_signal_produces_no_trades() -> None:
    frame, htf = make_frames()
    # Remove the confirmation and subsequent candles so no setup exists.
    frame = frame.iloc[:414]
    result = Backtester(
        settings=settings(),
        frames={"BTC/USDT:USDT": {"15m": frame, "1h": htf}},
        symbols=["BTC/USDT:USDT"],
    ).run()
    assert result.trades == []
    assert result.metrics["total_return_pct"] == 0.0


def test_start_end_filter_does_not_use_future_signals() -> None:
    frame, htf = make_frames(continuation=True)
    result = Backtester(
        settings=settings(),
        frames={"BTC/USDT:USDT": {"15m": frame, "1h": htf}},
        symbols=["BTC/USDT:USDT"],
        start=pd.Timestamp("2024-01-05 09:00", tz="UTC").to_pydatetime(),
    ).run()
    assert result.trades == []
