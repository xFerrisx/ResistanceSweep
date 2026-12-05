"""Deterministic synthetic OHLCV used by the test-suite.

The pattern is intentionally explicit so the tests document the exact setup:
a confirmed swing high at 101, a sweep candle that trades to 101.2 and closes at
99.8 with a long upper wick, then a bearish confirmation candle closing at 99.3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_frames(*, continuation: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp("2024-01-01", tz="UTC")
    n = 440 if continuation else 416
    idx = pd.date_range(start, periods=n, freq="15min")

    open_ = np.full(n, 100.0)
    high = np.full(n, 100.2)
    low = np.full(n, 99.8)
    close = np.full(n, 100.0)
    volume = np.full(n, 100.0)

    pivot = 410
    open_[pivot] = 100.2
    high[pivot] = 101.0
    low[pivot] = 99.9
    close[pivot] = 100.3
    volume[pivot] = 150.0

    for index in range(pivot + 1, pivot + 4):
        open_[index] = 100.3
        high[index] = 100.5
        low[index] = 99.9
        close[index] = 100.1
        volume[index] = 110.0

    sweep = 414
    open_[sweep] = 99.7
    high[sweep] = 101.2
    low[sweep] = 99.5
    close[sweep] = 99.8
    volume[sweep] = 300.0

    confirmation = 415
    open_[confirmation] = 99.8
    high[confirmation] = 99.9
    low[confirmation] = 99.1
    close[confirmation] = 99.3
    volume[confirmation] = 150.0

    if continuation:
        open_[416] = 99.25
        high[416] = 99.55
        low[416] = 99.1
        close[416] = 99.3

        open_[417] = 98.9
        high[417] = 99.0
        low[417] = 95.6
        close[417] = 96.0

        open_[418] = 96.0
        high[418] = 96.2
        low[418] = 92.5
        close[418] = 93.0

        for index in range(419, n):
            open_[index] = 93.0
            high[index] = 93.3
            low[index] = 92.7
            close[index] = 93.0

    frame_15m = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )
    htf_index = pd.date_range(pd.Timestamp("2023-12-15", tz="UTC"), periods=600, freq="1h")
    htf_close = 110.0 - np.arange(600) * 0.03
    frame_1h = pd.DataFrame(
        {
            "open": htf_close + 0.2,
            "high": htf_close + 0.5,
            "low": htf_close - 0.5,
            "close": htf_close,
            "volume": np.full(600, 1000.0),
        },
        index=htf_index,
    )
    return frame_15m, frame_1h
