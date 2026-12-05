from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from main import next_candle_close
from state_store import Trade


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
