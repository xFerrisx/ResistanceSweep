from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from main import _find_open_limit_exit, _find_open_stop, next_candle_close
from state_store import OrderSnapshot, Trade


def test_next_candle_close_rounds_forward() -> None:
    now = datetime(2024, 1, 1, 12, 7, 30, tzinfo=UTC)
    result = next_candle_close(now, pd.Timedelta(minutes=15))
    assert result == datetime(2024, 1, 1, 12, 15, tzinfo=UTC)

    boundary = datetime(2024, 1, 1, 12, 15, tzinfo=UTC)
    assert next_candle_close(boundary, pd.Timedelta(minutes=15)) == datetime(
        2024, 1, 1, 12, 30, tzinfo=UTC
    )


def test_trade_has_symbol_and_order_id_helpers() -> None:
    trade = Trade(
        id="t",
        symbol="BTC/USDT:USDT",
        sl_order_id="a",
        tp1_order_id="b",
        tp2_order_id="c",
        be_stop_order_id="d",
    )
    from main import _trade_order_ids

    assert _trade_order_ids(trade) == ["a", "b", "c", "d"]


def _order(order_id: str, side: str, kind: str, price: float) -> OrderSnapshot:
    return OrderSnapshot(
        id=order_id,
        symbol="ETH/USDT:USDT",
        side=side,
        type=kind,
        amount=1.0,
        filled=0.0,
        remaining=1.0,
        price=None if kind == "stop" else price,
        stop_price=price if kind == "stop" else None,
        status="open",
        reduce_only=True,
    )


def test_long_protective_order_helpers_use_sell_side() -> None:
    orders = [
        _order("long-sl", "sell", "stop", 99.0),
        _order("long-tp", "sell", "limit", 103.0),
    ]
    assert _find_open_stop(orders, "ETH/USDT:USDT", 99.0, None, side="long").id == "long-sl"
    assert _find_open_limit_exit(orders, "ETH/USDT:USDT", 103.0, None, side="long").id == "long-tp"
    assert _find_open_stop(orders, "ETH/USDT:USDT", 99.0, None, side="short") is None
    assert _find_open_limit_exit(orders, "ETH/USDT:USDT", 103.0, None, side="short") is None
