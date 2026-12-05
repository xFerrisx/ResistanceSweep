from __future__ import annotations

import pandas as pd
import pytest

from data import find_ohlcv_file, load_ohlcv, safe_symbol_name, write_ohlcv
from tests.synthetic import make_frames


def test_csv_round_trip_and_path_convention(tmp_path) -> None:
    frame, _ = make_frames()
    path = tmp_path / safe_symbol_name("BTC/USDT:USDT") / "15m.csv"
    write_ohlcv(path, frame)
    assert find_ohlcv_file(tmp_path, "BTC/USDT:USDT", "15m") == path

    loaded = load_ohlcv(tmp_path, "BTC/USDT:USDT", "15m")
    assert str(loaded.index.tz) == "UTC"
    assert len(loaded) == len(frame)
    assert loaded["close"].iloc[-1] == pytest.approx(frame["close"].iloc[-1])


def test_missing_file_has_actionable_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        find_ohlcv_file(tmp_path, "SOL/USDT:USDT", "1h")


def test_safe_symbol_name() -> None:
    assert safe_symbol_name("BTC/USDT:USDT") == "BTC_USDT_USDT"


def test_start_end_filter(tmp_path) -> None:
    frame, _ = make_frames()
    path = tmp_path / "BTC_USDT_USDT" / "15m.csv"
    write_ohlcv(path, frame)
    start = pd.Timestamp("2024-01-05 00:00", tz="UTC").to_pydatetime()
    loaded = load_ohlcv(tmp_path, "BTC/USDT:USDT", "15m", start=start)
    assert loaded.index[0] >= pd.Timestamp(start)
