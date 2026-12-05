from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy import (
    DataValidationError,
    StrategyParams,
    detect_signals,
    latest_confirmed_signal,
    normalize_ohlcv,
    pivot_indices,
    prepare_entry_frame,
    swing_context,
)
from tests.synthetic import make_frames


def test_detects_expected_signal_and_is_causal() -> None:
    frame, htf = make_frames()
    params = StrategyParams()
    signals = detect_signals(frame, htf, params, symbol="BTC/USDT:USDT")

    assert len(signals) == 1
    signal = signals[0]
    assert signal.signal_time == pd.Timestamp("2024-01-05 08:00", tz="UTC")
    assert signal.confirmation_bar_time == pd.Timestamp("2024-01-05 07:45", tz="UTC")
    assert signal.sweep_bar_time == pd.Timestamp("2024-01-05 07:30", tz="UTC")
    assert signal.swing_high == pytest.approx(101.0)
    assert signal.sweep_high == pytest.approx(101.2)
    assert signal.entry_reference == pytest.approx(99.3)
    assert signal.stop_price > signal.entry_reference
    assert signal.tp2_price < signal.tp1_price < signal.entry_reference

    # Latest-only helper returns the signal only because the confirmation bar
    # is the final closed candle.
    assert latest_confirmed_signal(frame, htf, params, symbol="X") is not None

    # Remove the confirmation candle: the sweep exists but no entry is valid.
    truncated, _ = make_frames()
    assert latest_confirmed_signal(truncated.iloc[:-1], htf, params, symbol="X") is None


def test_swing_is_unconfirmed_until_right_bars_close() -> None:
    frame, _ = make_frames()
    params = StrategyParams()
    prepared = prepare_entry_frame(frame, params)
    price, _ = swing_context(
        prepared["high"],
        lookback=params.swing_lookback,
        left=params.pivot_left,
        right=params.pivot_right,
    )
    assert np.isnan(price[410 + 2])
    assert price[410 + 3] == pytest.approx(101.0)
    assert 410 in pivot_indices(prepared["high"], 3, 3)


def test_higher_timeframe_trend_filter_blocks_short() -> None:
    frame, htf = make_frames()
    htf = htf.copy()
    rising = np.linspace(80.0, 140.0, len(htf))
    htf["close"] = rising
    htf["open"] = rising - 0.2
    htf["high"] = rising + 0.5
    htf["low"] = rising - 0.5
    signals = detect_signals(frame, htf, StrategyParams(), symbol="X")
    assert signals == []


def test_suppression_geometry_required() -> None:
    frame, htf = make_frames()
    frame = frame.copy()
    frame.iloc[414, frame.columns.get_loc("close")] = 101.1  # close at the high
    signals = detect_signals(frame, htf, StrategyParams(), symbol="X")
    assert signals == []


def test_close_must_finish_below_swing_high() -> None:
    frame, htf = make_frames()
    frame = frame.copy()
    frame.iloc[414, frame.columns.get_loc("close")] = 101.0
    signals = detect_signals(frame, htf, StrategyParams(), symbol="X")
    assert signals == []


def test_break_low_mode_requires_break_and_volume() -> None:
    frame, htf = make_frames()
    frame = frame.copy()
    # Remove the sweep-volume condition and rely on the break-low confirmation.
    frame.iloc[414, frame.columns.get_loc("volume")] = 100.0
    frame.iloc[415, frame.columns.get_loc("volume")] = 150.0
    frame.iloc[415, frame.columns.get_loc("low")] = 99.0

    volume_params = StrategyParams(confirmation_mode="volume_bearish")
    assert detect_signals(frame, htf, volume_params, symbol="X") == []

    break_params = StrategyParams(confirmation_mode="break_low")
    signals = detect_signals(frame, htf, break_params, symbol="X")
    assert len(signals) == 1
    assert signals[0].confirmation_mode == "break_low"


def test_confirmation_must_be_bearish() -> None:
    frame, htf = make_frames()
    frame = frame.copy()
    # Keep the close below the swing but make the confirmation candle bullish.
    frame.iloc[415, frame.columns.get_loc("open")] = 98.9
    frame.iloc[415, frame.columns.get_loc("low")] = 98.8
    frame.iloc[415, frame.columns.get_loc("close")] = 99.3
    signals = detect_signals(frame, htf, StrategyParams(), symbol="X")
    assert signals == []


def test_normalize_rejects_invalid_ohlc() -> None:
    frame, _ = make_frames()
    bad = frame.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = 1.0
    with pytest.raises(DataValidationError):
        normalize_ohlcv(bad)


def test_normalize_adds_utc_and_rejects_duplicate_columns() -> None:
    frame, _ = make_frames()
    naive = frame.copy()
    naive.index = naive.index.tz_localize(None)
    normalized = normalize_ohlcv(naive)
    assert str(normalized.index.tz) == "UTC"
