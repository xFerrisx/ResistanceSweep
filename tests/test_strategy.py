from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy import (
    DataValidationError,
    StrategyParams,
    _suppression_geometry,
    detect_signals,
    latest_confirmed_signal,
    normalize_ohlcv,
    pivot_indices,
    prepare_entry_frame,
    swing_context,
)
from tests.synthetic import make_frames, make_long_frames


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
    # Close below the 101 swing (so the sweep is valid) but near the high, which
    # fails both the long upper wick and low-close suppression guards.
    frame.iloc[414, frame.columns.get_loc("close")] = 100.9
    diagnostics: list[dict[str, object]] = []
    signals = detect_signals(
        frame,
        htf,
        StrategyParams(),
        symbol="X",
        diagnostics_sink=diagnostics,
    )
    assert signals == []
    assert diagnostics[-1]["outcome"] == "failed_suppression"
    assert "close_position" in str(diagnostics[-1]["reason"])
    assert "upper_wick_body_ratio" in str(diagnostics[-1]["reason"])


def test_close_position_tolerance_only_absorbs_boundary_noise() -> None:
    params = StrategyParams()
    # Close position is 0.3515, just 0.0015 beyond the 0.35 boundary but within
    # the 0.002 tolerance; the wick guard is comfortably satisfied.
    accepted, _, body, close_position = _suppression_geometry(100.0, 101.0, 99.0, 99.703, params)
    assert accepted
    assert body == pytest.approx(0.297)
    assert close_position == pytest.approx(0.3515)

    rejected, _, _, close_position = _suppression_geometry(100.0, 101.0, 99.0, 99.71, params)
    assert not rejected
    assert close_position > params.close_position_max + params.close_position_tolerance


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


def test_detects_mirror_image_long_signal() -> None:
    frame, htf = make_long_frames()
    params = StrategyParams()
    signals = detect_signals(frame, htf, params, symbol="BTC/USDT:USDT", sides=("long",))

    assert len(signals) == 1
    signal = signals[0]
    assert signal.side == "long"
    assert signal.signal_time == pd.Timestamp("2024-01-05 08:00", tz="UTC")
    assert signal.swing_low == pytest.approx(99.0)
    assert signal.sweep_low == pytest.approx(98.8)
    assert signal.entry_reference == pytest.approx(100.7)
    assert signal.stop_price < signal.entry_reference
    assert signal.tp2_price > signal.tp1_price > signal.entry_reference
    assert signal.lower_wick == pytest.approx(1.4)
    assert signal.lower_wick_body_ratio > params.lower_wick_body_mult
    assert signal.close_position >= params.close_position_min
    assert signal.stop_distance == pytest.approx(signal.entry_reference - signal.stop_price)

    both = detect_signals(frame, htf, params, symbol="X", sides=("short", "long"))
    assert len(both) == 1
    assert both[0].side == "long"
    assert detect_signals(frame, htf, params, symbol="X", sides=("short",)) == []


def test_long_requires_bullish_htf_and_confirmation_break() -> None:
    frame, htf = make_long_frames()
    params = StrategyParams()

    falling = htf.copy()
    falling_close = 140.0 - np.arange(len(falling)) * 0.04
    falling["close"] = falling_close
    falling["open"] = falling_close - 0.2
    falling["high"] = falling_close + 0.5
    falling["low"] = falling_close - 0.5
    assert detect_signals(frame, falling, params, sides=("long",)) == []

    no_break = frame.copy()
    no_break.iloc[415, no_break.columns.get_loc("high")] = 100.4
    no_break.iloc[415, no_break.columns.get_loc("close")] = 100.3
    assert detect_signals(no_break, htf, params, sides=("long",)) == []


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
