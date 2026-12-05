"""Pure market-structure and signal logic for the 15m resistance-sweep strategy.

This module is intentionally free of exchange, state, and async dependencies.
The live bot and the backtester call the exact same functions, so a change to
the strategy cannot silently diverge between environments.

Candle convention
-----------------
Every DataFrame uses a timezone-aware UTC ``DatetimeIndex`` whose value is the
candle **open** time.  A candle's close time is ``index + timeframe``.  Inputs
must contain only closed candles; the live executor removes the forming candle
before calling these functions.  ``strategy.closed_candles`` is provided as an
extra guard for callers that fetch raw OHLCV.

Signal convention
-----------------
A setup is detected only after the *confirmation* 15m candle has closed.  The
signal time is therefore the confirmation candle's close, and the entry is
attempted on the next candle.  No function peeks at a later candle to decide
whether an earlier setup was valid.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from telemetry import FunnelCounters

EntryTimeframe = Literal["15m"]
HtfTimeframe = Literal["1h"]
ConfirmationMode = Literal["volume_bearish", "break_low", "either"]

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
TIMEFRAME_TO_TIMEDELTA = {
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
}
DEFAULT_ENTRY_DELTA = pd.Timedelta(minutes=15)


class DataValidationError(ValueError):
    """Raised when OHLCV input cannot be used safely."""


@dataclass(frozen=True, slots=True)
class StrategyParams:
    """All strategy tunables in one immutable object.

    Construct from :meth:`config.Settings.strategy_params`, from CLI arguments,
    or directly in tests.
    """

    timeframe: EntryTimeframe = "15m"
    htf: HtfTimeframe = "1h"
    htf_ema_period: int = 200
    swing_lookback: int = 24
    pivot_left: int = 3
    pivot_right: int = 3
    atr_period: int = 14
    volume_sma_period: int = 20
    sweep_proximity_atr: float = 0.15
    upper_wick_body_mult: float = 2.0
    close_position_max: float = 0.35
    confirmation_mode: ConfirmationMode = "volume_bearish"
    sweep_volume_mult: float = 1.3
    break_low_volume_mult: float = 1.0
    stop_atr_buffer: float = 0.5
    tp1_r_multiple: float = 1.5
    tp2_r_multiple: float = 2.8

    def __post_init__(self) -> None:
        if self.timeframe not in TIMEFRAME_TO_TIMEDELTA:
            raise ValueError(f"Unsupported entry timeframe: {self.timeframe}")
        if self.htf not in TIMEFRAME_TO_TIMEDELTA:
            raise ValueError(f"Unsupported HTF timeframe: {self.htf}")
        if self.htf_ema_period < 2:
            raise ValueError("htf_ema_period must be >= 2")
        if self.swing_lookback < self.pivot_left + self.pivot_right:
            raise ValueError("swing_lookback is too short for the pivot window")
        if self.confirmation_mode not in ("volume_bearish", "break_low", "either"):
            raise ValueError(f"Unknown confirmation mode: {self.confirmation_mode}")
        if not 0.0 < self.close_position_max <= 1.0:
            raise ValueError("close_position_max must be in (0, 1]")
        if self.upper_wick_body_mult < 0:
            raise ValueError("upper_wick_body_mult must be non-negative")
        if self.sweep_proximity_atr < 0:
            raise ValueError("sweep_proximity_atr must be non-negative")
        if self.stop_atr_buffer < 0:
            raise ValueError("stop_atr_buffer must be non-negative")
        if not 0.0 < self.tp1_r_multiple < self.tp2_r_multiple:
            raise ValueError("TP R-multiples must satisfy 0 < TP1 < TP2")

    @property
    def entry_delta(self) -> pd.Timedelta:
        return TIMEFRAME_TO_TIMEDELTA[self.timeframe]

    @property
    def htf_delta(self) -> pd.Timedelta:
        return TIMEFRAME_TO_TIMEDELTA[self.htf]


@dataclass(frozen=True, slots=True)
class Signal:
    """A confirmed short setup.

    Prices are planning levels calculated from the confirmation close.  The
    executor recalculates TP levels from the actual fill while keeping the
    structural stop fixed.
    """

    symbol: str
    signal_time: pd.Timestamp
    sweep_bar_time: pd.Timestamp
    confirmation_bar_time: pd.Timestamp
    entry_reference: float
    swing_high: float
    sweep_high: float
    sweep_low: float
    atr: float
    stop_price: float
    stop_distance: float
    tp1_price: float
    tp2_price: float
    confirmation_mode: str
    sweep_volume_ratio: float
    confirmation_volume_ratio: float
    upper_wick: float = 0.0
    body: float = 0.0
    upper_wick_body_ratio: float = 0.0

    @property
    def side(self) -> Literal["short"]:
        return "short"

    @property
    def signal_id(self) -> str:
        return f"{self.symbol}|{self.signal_time.isoformat()}"


# ---------------------------------------------------------------------------
# Data validation and indicators
# ---------------------------------------------------------------------------


def normalize_ohlcv(df: pd.DataFrame, *, name: str = "OHLCV") -> pd.DataFrame:
    """Return a validated, UTC-indexed, numeric OHLCV frame.

    Naive timestamps are interpreted as UTC rather than local time.  Duplicate
    timestamps keep the latest row.  Invalid price relationships are rejected;
    silently accepting them would make the backtest untrustworthy.
    """

    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(f"{name} must be a pandas DataFrame")
    missing = [column for column in OHLCV_COLUMNS if column not in df.columns]
    if missing:
        raise DataValidationError(f"{name} is missing columns: {missing}")
    if df.empty:
        raise DataValidationError(f"{name} is empty")

    frame = df.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        if "timestamp" not in frame.columns:
            raise DataValidationError(f"{name} needs a DatetimeIndex or a timestamp column")
        frame = frame.set_index("timestamp")
    if not isinstance(frame.index, pd.DatetimeIndex):
        try:
            frame.index = pd.to_datetime(frame.index, utc=True)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"{name} index could not be converted to datetime") from exc
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise DataValidationError(f"{name} index could not be converted to datetime")

    index = pd.DatetimeIndex(frame.index)
    if index.isna().any():
        raise DataValidationError(f"{name} contains invalid timestamps")
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    frame.index = index
    frame.index.name = "timestamp"

    frame = frame[list(OHLCV_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.dropna(subset=list(OHLCV_COLUMNS))
    if frame.empty:
        raise DataValidationError(f"{name} has no complete OHLCV rows")
    if not np.isfinite(frame[list(OHLCV_COLUMNS)].to_numpy(dtype=float)).all():
        raise DataValidationError(f"{name} contains non-finite values")

    high = frame["high"]
    low = frame["low"]
    open_ = frame["open"]
    close = frame["close"]
    tolerance = (high.abs().clip(lower=1.0)) * 1e-10
    bad = (
        (high + tolerance < open_)
        | (high + tolerance < close)
        | (low - tolerance > open_)
        | (low - tolerance > close)
        | (high + tolerance < low)
        | (frame["volume"] < 0)
    )
    if bool(bad.any()):
        first = frame.index[bad][0]
        raise DataValidationError(f"{name} contains invalid OHLCV at {first}")
    return frame


def closed_candles(
    df: pd.DataFrame,
    timeframe: str,
    now: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Drop any candle whose close time is still in the future.

    This is the live-loop's guard against evaluating a forming candle.  The
    exchange may include the in-progress candle in a fetch; that row is removed
    here using an explicit UTC clock.
    """

    if timeframe not in TIMEFRAME_TO_TIMEDELTA:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    frame = normalize_ohlcv(df)
    current = _as_utc_timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    close_times = frame.index + TIMEFRAME_TO_TIMEDELTA[timeframe]
    return frame.loc[close_times <= current].copy()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average with a warm-up of ``period`` observations."""

    if period < 1:
        raise ValueError("period must be positive")
    return series.astype(float).ewm(span=period, adjust=False, min_periods=period).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """Wilder true range for a validated OHLCV frame."""

    previous_close = df["close"].shift(1)
    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's Average True Range (shared by live and backtest)."""

    if period < 1:
        raise ValueError("period must be positive")
    return true_range(df).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def volume_sma(volume: pd.Series, period: int = 20) -> pd.Series:
    """Simple moving average of volume, including the current closed candle."""

    if period < 1:
        raise ValueError("period must be positive")
    return volume.astype(float).rolling(period, min_periods=period).mean()


def prepare_entry_frame(df: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    """Add ATR and volume-SMA features to a closed 15m frame."""

    frame = normalize_ohlcv(df, name=f"{params.timeframe} frame")
    frame = frame.copy()
    frame["atr"] = atr(frame, params.atr_period)
    frame["volume_sma"] = volume_sma(frame["volume"], params.volume_sma_period)
    frame["close_time"] = frame.index + params.entry_delta
    return frame


def prepare_htf_frame(df: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    """Add the HTF EMA trend filter to a closed 1H frame."""

    frame = normalize_ohlcv(df, name=f"{params.htf} frame")
    frame = frame.copy()
    frame["ema"] = ema(frame["close"], params.htf_ema_period)
    frame["close_time"] = frame.index + params.htf_delta
    return frame


def align_htf_trend(
    entry_frame: pd.DataFrame,
    htf_frame: pd.DataFrame,
    *,
    entry_delta: pd.Timedelta = DEFAULT_ENTRY_DELTA,
) -> pd.DataFrame:
    """Attach the latest *closed* 1H trend state to each 15m candle.

    ``merge_asof`` deliberately includes an HTF candle that closes at exactly
    the same instant as the 15m candle; it is already closed then.  A 1H candle
    closing later is never used.
    """

    left = pd.DataFrame(
        {
            "bar_time": entry_frame.index,
            "signal_time": entry_frame.index + entry_delta,
        }
    ).sort_values("signal_time")
    right = pd.DataFrame(
        {
            "htf_close_time": htf_frame["close_time"],
            "htf_close": htf_frame["close"],
            "htf_ema": htf_frame["ema"],
        }
    ).sort_values("htf_close_time")
    merged = pd.merge_asof(
        left,
        right,
        left_on="signal_time",
        right_on="htf_close_time",
        direction="backward",
        allow_exact_matches=True,
    )
    trend_ok = (merged["htf_close"] < merged["htf_ema"]).fillna(False).to_numpy(dtype=bool)
    entry_frame = entry_frame.copy()
    entry_frame["htf_bearish"] = trend_ok
    return entry_frame


# ---------------------------------------------------------------------------
# Swing detection
# ---------------------------------------------------------------------------


def pivot_indices(
    high: pd.Series,
    left: int = 3,
    right: int = 3,
) -> list[int]:
    """Return strict fractal swing-high positions.

    ``high[i]`` must be strictly greater than every high in
    ``[i-left, i+right]`` (excluding itself).  A pivot is only knowable once the
    ``right`` following candles have closed.
    """

    if left < 1 or right < 1:
        raise ValueError("pivot left/right must be >= 1")
    values = high.to_numpy(dtype=float)
    n = len(values)
    pivots: list[int] = []
    for idx in range(left, n - right):
        center = values[idx]
        if not np.isfinite(center):
            continue
        window = np.concatenate((values[idx - left : idx], values[idx + 1 : idx + right + 1]))
        if window.size and center > float(np.max(window)):
            pivots.append(idx)
    return pivots


def swing_context(
    high: pd.Series,
    lookback: int,
    left: int,
    right: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the latest confirmed swing price and pivot index for every bar.

    At bar ``i`` only pivots with ``pivot_index + right <= i`` are eligible, and
    the pivot must be no older than ``lookback`` bars.  The implementation keeps
    a single most-recent pivot: if that pivot is too old, every earlier pivot is
    older still and therefore also ineligible.
    """

    values = high.to_numpy(dtype=float)
    n = len(values)
    pivot_idx = pivot_indices(high, left=left, right=right)
    prices = np.full(n, np.nan, dtype=float)
    indices = np.full(n, -1, dtype=int)

    cursor = 0
    current_pivot: int | None = None
    for idx in range(n):
        while cursor < len(pivot_idx) and pivot_idx[cursor] + right <= idx:
            current_pivot = pivot_idx[cursor]
            cursor += 1
        if current_pivot is not None and current_pivot >= idx - lookback:
            prices[idx] = values[current_pivot]
            indices[idx] = current_pivot
    return prices, indices


def latest_swing_high(df: pd.DataFrame, params: StrategyParams) -> float | None:
    """Convenience helper returning the latest confirmed swing high, if any."""

    prepared = prepare_entry_frame(df, params)
    prices, _ = swing_context(
        prepared["high"],
        lookback=params.swing_lookback,
        left=params.pivot_left,
        right=params.pivot_right,
    )
    value = prices[-1]
    return None if not np.isfinite(value) else float(value)


# ---------------------------------------------------------------------------
# Setup detection
# ---------------------------------------------------------------------------


def _as_utc_timestamp(value: pd.Timestamp | str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _suppression_geometry(
    open_: float,
    high: float,
    low: float,
    close: float,
    params: StrategyParams,
) -> tuple[bool, float, float]:
    candle_range = high - low
    if candle_range <= 0:
        return False, 0.0, 0.0
    body = abs(close - open_)
    upper_wick = high - max(open_, close)
    wick_ok = upper_wick >= params.upper_wick_body_mult * body
    close_ok = close <= low + params.close_position_max * candle_range
    return bool(wick_ok and close_ok), upper_wick, body


def _confirmation_ok(
    sweep: pd.Series,
    confirmation: pd.Series,
    params: StrategyParams,
) -> tuple[bool, float, float]:
    sweep_ratio = (
        float(sweep["volume"] / sweep["volume_sma"])
        if np.isfinite(sweep["volume_sma"]) and sweep["volume_sma"] > 0
        else float("nan")
    )
    confirmation_ratio = (
        float(confirmation["volume"] / confirmation["volume_sma"])
        if np.isfinite(confirmation["volume_sma"]) and confirmation["volume_sma"] > 0
        else float("nan")
    )

    volume_bearish = bool(
        np.isfinite(sweep_ratio)
        and sweep_ratio >= params.sweep_volume_mult
        and confirmation["close"] < confirmation["open"]
    )
    break_low = bool(
        np.isfinite(confirmation_ratio)
        and confirmation_ratio >= params.break_low_volume_mult
        and confirmation["close"] < confirmation["open"]
        and confirmation["low"] < sweep["low"]
    )

    if params.confirmation_mode == "volume_bearish":
        ok = volume_bearish
    elif params.confirmation_mode == "break_low":
        ok = break_low
    else:
        ok = volume_bearish or break_low
    return ok, sweep_ratio, confirmation_ratio


def detect_signals(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    params: StrategyParams,
    *,
    symbol: str = "",
    telemetry: FunnelCounters | None = None,
    latest_only: bool = False,
    telemetry_from: pd.Timestamp | None = None,
) -> list[Signal]:
    """Detect confirmed signals in the supplied closed-candle history.

    The function uses no future 1H or 15m candle.  A signal is only emitted when
    its confirmation candle is the bar immediately after the sweep candle.
    ``telemetry`` is optional; when supplied, each evaluated confirmation candle
    increments exactly one funnel outcome.  ``latest_only`` is used by the live
    loop so a 500-bar history does not inflate the per-cycle counters.
    """

    entry = prepare_entry_frame(df_15m, params)
    htf = prepare_htf_frame(df_1h, params)
    entry = align_htf_trend(entry, htf, entry_delta=params.entry_delta)

    swing_price, swing_idx = swing_context(
        entry["high"],
        lookback=params.swing_lookback,
        left=params.pivot_left,
        right=params.pivot_right,
    )

    signals: list[Signal] = []
    minimum_index = (
        max(
            params.atr_period,
            params.volume_sma_period,
            params.pivot_left + params.pivot_right,
        )
        + 3
    )
    first_index = max(2, minimum_index)
    last_index = len(entry) - 1
    if latest_only:
        first_index = last_index
    if first_index < max(2, minimum_index) or first_index > last_index:
        if telemetry is not None:
            telemetry.record_outcome("insufficient_data", symbol=symbol)
        return signals

    def record(outcome: str) -> None:
        if telemetry is not None:
            telemetry.record_outcome(outcome, symbol=symbol)

    cutoff = _as_utc_timestamp(telemetry_from) if telemetry_from is not None else None
    for confirmation_idx in range(first_index, last_index + 1):
        if cutoff is not None:
            signal_close = entry.index[confirmation_idx] + params.entry_delta
            if signal_close < cutoff:
                continue
        # Trend rejection is checked first so the funnel is mutually exclusive
        # and the expensive geometry work is skipped.
        confirmation = entry.iloc[confirmation_idx]
        if not bool(confirmation["htf_bearish"]):
            record("rejected_htf")
            continue

        sweep_idx = confirmation_idx - 1
        swing_high = swing_price[sweep_idx]
        if not np.isfinite(swing_high):
            record("no_swing")
            continue

        sweep = entry.iloc[sweep_idx]
        candle_atr = float(sweep["atr"])
        if not np.isfinite(candle_atr) or candle_atr <= 0:
            record("invalid_atr")
            continue

        proximity = params.sweep_proximity_atr * candle_atr
        swept_or_tested = bool(
            sweep["high"] > swing_high or sweep["high"] >= swing_high - proximity
        )
        if not swept_or_tested or sweep["close"] >= swing_high:
            record("rejected_sweep")
            continue

        suppression_ok, upper_wick, body = _suppression_geometry(
            float(sweep["open"]),
            float(sweep["high"]),
            float(sweep["low"]),
            float(sweep["close"]),
            params,
        )
        if not suppression_ok:
            record("failed_suppression")
            continue

        confirmation_ok, sweep_ratio, confirmation_ratio = _confirmation_ok(
            sweep, confirmation, params
        )
        if not confirmation_ok:
            record("failed_confirmation")
            continue

        entry_reference = float(confirmation["close"])
        sweep_high = float(max(sweep["high"], swing_high))
        stop_price = sweep_high + params.stop_atr_buffer * candle_atr
        stop_distance = stop_price - entry_reference
        if stop_distance <= 0:
            record("invalid_stop")
            continue

        tp1_price = entry_reference - params.tp1_r_multiple * stop_distance
        tp2_price = entry_reference - params.tp2_r_multiple * stop_distance
        signal_time = entry.index[confirmation_idx] + params.entry_delta
        signals.append(
            Signal(
                symbol=symbol,
                signal_time=signal_time,
                sweep_bar_time=entry.index[sweep_idx],
                confirmation_bar_time=entry.index[confirmation_idx],
                entry_reference=entry_reference,
                swing_high=float(swing_high),
                sweep_high=sweep_high,
                sweep_low=float(sweep["low"]),
                atr=candle_atr,
                stop_price=float(stop_price),
                stop_distance=float(stop_distance),
                tp1_price=float(tp1_price),
                tp2_price=float(tp2_price),
                confirmation_mode=params.confirmation_mode,
                sweep_volume_ratio=float(sweep_ratio),
                confirmation_volume_ratio=float(confirmation_ratio),
                upper_wick=float(upper_wick),
                body=float(body),
                upper_wick_body_ratio=float(upper_wick / max(body, 1e-12)),
            )
        )
        record("signal")
    return signals


def latest_confirmed_signal(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    params: StrategyParams,
    *,
    symbol: str = "",
    telemetry: FunnelCounters | None = None,
) -> Signal | None:
    """Return a signal only if the most recent closed 15m candle produced it.

    The live bot calls this immediately after a candle close.  Looking only at
    the last confirmation bar prevents stale entries after a restart or a
    missed scheduler tick and ensures telemetry counts one candle per cycle.
    """

    if len(df_15m) < 3:
        if telemetry is not None:
            telemetry.record_outcome("insufficient_data", symbol=symbol)
        return None
    signals = detect_signals(
        df_15m,
        df_1h,
        params,
        symbol=symbol,
        telemetry=telemetry,
        latest_only=True,
    )
    if not signals:
        return None
    last_open = _as_utc_timestamp(df_15m.index[-1])
    last_close = last_open + params.entry_delta
    signal = signals[-1]
    return signal if signal.signal_time == last_close else None


def signals_by_time(signals: Sequence[Signal]) -> dict[pd.Timestamp, Signal]:
    """Index signals by close time for event-driven backtests."""

    return {signal.signal_time: signal for signal in signals}
