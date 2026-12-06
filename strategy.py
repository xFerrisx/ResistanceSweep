"""Pure market-structure logic for the 15m long/short liquidity-sweep strategies.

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
Side = Literal["short", "long"]
ConfirmationMode = Literal["volume_bearish", "break_low", "either"]
LongConfirmationMode = Literal["volume_bullish", "break_high", "either"]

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
    lower_wick_body_mult: float = 2.0
    close_position_min: float = 0.65
    close_position_tolerance: float = 0.002
    long_confirmation_mode: LongConfirmationMode = "break_high"
    sweep_volume_mult: float = 1.3
    break_low_volume_mult: float = 1.0
    break_high_volume_mult: float = 1.0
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
        if self.long_confirmation_mode not in ("volume_bullish", "break_high", "either"):
            raise ValueError(f"Unknown long confirmation mode: {self.long_confirmation_mode}")
        if not 0.0 < self.close_position_max <= 1.0:
            raise ValueError("close_position_max must be in (0, 1]")
        if not 0.0 <= self.close_position_min < 1.0:
            raise ValueError("close_position_min must be in [0, 1)")
        if not 0.0 <= self.close_position_tolerance < 0.1:
            raise ValueError("close_position_tolerance must be in [0, 0.1)")
        if self.upper_wick_body_mult < 0 or self.lower_wick_body_mult < 0:
            raise ValueError("wick/body multipliers must be non-negative")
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
    """A confirmed short or long liquidity-sweep setup.

    Prices are planning levels calculated from the confirmation close. The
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
    side: Side = "short"
    swing_low: float = 0.0
    lower_wick: float = 0.0
    lower_wick_body_ratio: float = 0.0
    close_position: float = 0.0

    @property
    def signal_id(self) -> str:
        return f"{self.symbol}|{self.side}|{self.signal_time.isoformat()}"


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
    bearish = (merged["htf_close"] < merged["htf_ema"]).fillna(False).to_numpy(dtype=bool)
    bullish = (merged["htf_close"] > merged["htf_ema"]).fillna(False).to_numpy(dtype=bool)
    entry_frame = entry_frame.copy()
    entry_frame["htf_bearish"] = bearish
    entry_frame["htf_bullish"] = bullish
    entry_frame["htf_close"] = merged["htf_close"].to_numpy()
    entry_frame["htf_ema"] = merged["htf_ema"].to_numpy()
    return entry_frame


# ---------------------------------------------------------------------------
# Swing detection
# ---------------------------------------------------------------------------


def _pivot_indices(
    series: pd.Series,
    left: int,
    right: int,
    *,
    find_high: bool,
) -> list[int]:
    if left < 1 or right < 1:
        raise ValueError("pivot left/right must be >= 1")
    values = series.to_numpy(dtype=float)
    n = len(values)
    pivots: list[int] = []
    for idx in range(left, n - right):
        center = values[idx]
        if not np.isfinite(center):
            continue
        window = np.concatenate((values[idx - left : idx], values[idx + 1 : idx + right + 1]))
        if not window.size:
            continue
        extreme = float(np.max(window)) if find_high else float(np.min(window))
        if (find_high and center > extreme) or (not find_high and center < extreme):
            pivots.append(idx)
    return pivots


def pivot_indices(
    high: pd.Series,
    left: int = 3,
    right: int = 3,
) -> list[int]:
    """Return strict fractal swing-high positions."""

    return _pivot_indices(high, left, right, find_high=True)


def pivot_low_indices(
    low: pd.Series,
    left: int = 3,
    right: int = 3,
) -> list[int]:
    """Return strict fractal swing-low positions."""

    return _pivot_indices(low, left, right, find_high=False)


def _swing_context_from_values(
    values: np.ndarray,
    pivot_idx: list[int],
    lookback: int,
    right: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(values)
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


def swing_context(
    high: pd.Series,
    lookback: int,
    left: int,
    right: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the latest confirmed swing-high price/index for every bar."""

    values = high.to_numpy(dtype=float)
    return _swing_context_from_values(
        values,
        pivot_indices(high, left=left, right=right),
        lookback,
        right,
    )


def swing_low_context(
    low: pd.Series,
    lookback: int,
    left: int,
    right: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the latest confirmed swing-low price/index for every bar."""

    values = low.to_numpy(dtype=float)
    return _swing_context_from_values(
        values,
        pivot_low_indices(low, left=left, right=right),
        lookback,
        right,
    )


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


def latest_swing_low(df: pd.DataFrame, params: StrategyParams) -> float | None:
    """Convenience helper returning the latest confirmed swing low, if any."""

    prepared = prepare_entry_frame(df, params)
    prices, _ = swing_low_context(
        prepared["low"],
        lookback=params.swing_lookback,
        left=params.pivot_left,
        right=params.pivot_right,
    )
    value = prices[-1]
    return None if not np.isfinite(value) else float(value)


# ---------------------------------------------------------------------------
# Setup detection
# ---------------------------------------------------------------------------


def _optional_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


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
) -> tuple[bool, float, float, float]:
    candle_range = high - low
    if candle_range <= 0:
        return False, 0.0, 0.0, 0.0
    body = abs(close - open_)
    upper_wick = high - max(open_, close)
    close_position = (close - low) / candle_range
    wick_ok = upper_wick >= params.upper_wick_body_mult * body
    close_ok = close_position <= params.close_position_max + params.close_position_tolerance
    return bool(wick_ok and close_ok), upper_wick, body, close_position


def _rejection_geometry_long(
    open_: float,
    high: float,
    low: float,
    close: float,
    params: StrategyParams,
) -> tuple[bool, float, float, float]:
    candle_range = high - low
    if candle_range <= 0:
        return False, 0.0, 0.0, 0.0
    body = abs(close - open_)
    lower_wick = min(open_, close) - low
    close_position = (close - low) / candle_range
    wick_ok = lower_wick >= params.lower_wick_body_mult * body
    close_ok = close_position >= params.close_position_min - params.close_position_tolerance
    return bool(wick_ok and close_ok), lower_wick, body, close_position


def _volume_ratios(sweep: pd.Series, confirmation: pd.Series) -> tuple[float, float]:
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
    return sweep_ratio, confirmation_ratio


def _confirmation_ok(
    sweep: pd.Series,
    confirmation: pd.Series,
    params: StrategyParams,
) -> tuple[bool, float, float]:
    sweep_ratio, confirmation_ratio = _volume_ratios(sweep, confirmation)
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


def _confirmation_ok_long(
    sweep: pd.Series,
    confirmation: pd.Series,
    params: StrategyParams,
) -> tuple[bool, float, float]:
    """Bullish confirmation.

    ``break_high`` intentionally requires both the sweep-volume expansion and a
    high-volume bullish confirmation that trades through the sweep candle's
    high.  ``volume_bullish`` only requires the sweep volume and a bullish next
    candle, while ``either`` accepts either interpretation.
    """

    sweep_ratio, confirmation_ratio = _volume_ratios(sweep, confirmation)
    bullish = bool(confirmation["close"] > confirmation["open"])
    volume_bullish = bool(
        np.isfinite(sweep_ratio) and sweep_ratio >= params.sweep_volume_mult and bullish
    )
    break_high = bool(
        np.isfinite(sweep_ratio)
        and np.isfinite(confirmation_ratio)
        and sweep_ratio >= params.sweep_volume_mult
        and confirmation_ratio >= params.break_high_volume_mult
        and bullish
        and confirmation["high"] > sweep["high"]
    )
    if params.long_confirmation_mode == "volume_bullish":
        ok = volume_bullish
    elif params.long_confirmation_mode == "break_high":
        ok = break_high
    else:
        ok = volume_bullish or break_high
    return ok, sweep_ratio, confirmation_ratio


def _evaluate_side_at(
    entry: pd.DataFrame,
    confirmation_idx: int,
    side: Side,
    params: StrategyParams,
    symbol: str,
    swing_high_price: np.ndarray,
    swing_low_price: np.ndarray,
) -> tuple[Signal | None, str, dict[str, object]]:
    sweep_idx = confirmation_idx - 1
    sweep = entry.iloc[sweep_idx]
    confirmation = entry.iloc[confirmation_idx]
    candle_atr = float(sweep["atr"])
    entry_reference = float(confirmation["close"])
    signal_time = entry.index[confirmation_idx] + params.entry_delta
    detail: dict[str, object] = {
        "side": side,
        "symbol": symbol,
        "confirmation_bar_time": str(entry.index[confirmation_idx]),
        "sweep_bar_time": str(entry.index[sweep_idx]),
        "sweep_open": float(sweep["open"]),
        "sweep_high": float(sweep["high"]),
        "sweep_low": float(sweep["low"]),
        "sweep_close": float(sweep["close"]),
        "sweep_volume": float(sweep["volume"]),
        "atr": candle_atr,
        "htf_close": _optional_float(confirmation.get("htf_close")),
        "htf_ema": _optional_float(confirmation.get("htf_ema")),
        "entry_reference": entry_reference,
    }
    if not np.isfinite(candle_atr) or candle_atr <= 0:
        detail["reason"] = f"ATR {candle_atr:.8g} is not positive"
        return None, "invalid_atr", detail
    proximity = params.sweep_proximity_atr * candle_atr
    detail["sweep_proximity"] = proximity

    if side == "short":
        swing_high = swing_high_price[sweep_idx]
        detail["swing_high"] = _optional_float(swing_high)
        if not np.isfinite(swing_high):
            detail["reason"] = f"no confirmed swing high within {params.swing_lookback} bars"
            return None, "no_swing", detail
        swept_or_tested = bool(
            sweep["high"] > swing_high or sweep["high"] >= swing_high - proximity
        )
        detail["swept_or_tested"] = swept_or_tested
        if not swept_or_tested or sweep["close"] >= swing_high:
            detail["reason"] = (
                f"sweep high {sweep['high']:.8g} did not clear swing high "
                f"{swing_high:.8g} (proximity {proximity:.8g}); close "
                f"{sweep['close']:.8g} must be below the swing"
            )
            return None, "rejected_sweep", detail
        geometry_ok, upper_wick, body, close_position = _suppression_geometry(
            float(sweep["open"]),
            float(sweep["high"]),
            float(sweep["low"]),
            float(sweep["close"]),
            params,
        )
        wick_ratio = upper_wick / max(body, 1e-12)
        close_limit = params.close_position_max + params.close_position_tolerance
        detail.update(
            {
                "upper_wick": float(upper_wick),
                "body": float(body),
                "wick_body_ratio": float(wick_ratio),
                "wick_body_ratio_required": params.upper_wick_body_mult,
                "close_position": float(close_position),
                "close_position_max": params.close_position_max,
                "close_position_limit": close_limit,
                "geometry_ok": geometry_ok,
            }
        )
        if not geometry_ok:
            failures = []
            if wick_ratio < params.upper_wick_body_mult:
                failures.append(
                    f"upper_wick_body_ratio {wick_ratio:.4f} < {params.upper_wick_body_mult:.4f}"
                )
            if close_position > close_limit:
                failures.append(
                    f"close_position {close_position:.4f} > {close_limit:.4f} "
                    f"(max {params.close_position_max:.4f})"
                )
            detail["reason"] = "; ".join(failures)
            return None, "failed_suppression", detail
        confirmation_ok, sweep_ratio, confirmation_ratio = _confirmation_ok(
            sweep, confirmation, params
        )
        detail.update(
            {
                "sweep_volume_ratio": float(sweep_ratio),
                "confirmation_volume_ratio": float(confirmation_ratio),
                "confirmation_bearish": bool(confirmation["close"] < confirmation["open"]),
                "confirmation_low": float(confirmation["low"]),
                "confirmation_mode": params.confirmation_mode,
                "sweep_volume_mult": params.sweep_volume_mult,
                "break_low_volume_mult": params.break_low_volume_mult,
            }
        )
        if not confirmation_ok:
            failures = []
            if params.confirmation_mode in ("volume_bearish", "either") and not (
                np.isfinite(sweep_ratio) and sweep_ratio >= params.sweep_volume_mult
            ):
                failures.append(
                    f"sweep_volume_ratio {sweep_ratio:.4f} < {params.sweep_volume_mult:.4f}"
                )
            if not bool(confirmation["close"] < confirmation["open"]):
                failures.append(
                    f"confirmation close {confirmation['close']:.8g} is not "
                    f"below its open {confirmation['open']:.8g}"
                )
            if params.confirmation_mode in ("break_low", "either") and not (
                np.isfinite(confirmation_ratio)
                and confirmation_ratio >= params.break_low_volume_mult
                and confirmation["low"] < sweep["low"]
            ):
                failures.append(
                    f"confirmation_volume_ratio {confirmation_ratio:.4f} or "
                    f"low {confirmation['low']:.8g} failed the break-low guard "
                    f"(needs >= {params.break_low_volume_mult:.4f} and "
                    f"< {sweep['low']:.8g})"
                )
            detail["reason"] = "; ".join(failures)
            return None, "failed_confirmation", detail
        sweep_extreme = float(max(sweep["high"], swing_high))
        stop_price = sweep_extreme + params.stop_atr_buffer * candle_atr
        stop_distance = stop_price - entry_reference
        detail.update(
            {
                "sweep_extreme": sweep_extreme,
                "stop_price": float(stop_price),
                "stop_distance": float(stop_distance),
            }
        )
        if stop_distance <= 0:
            detail["reason"] = f"stop {stop_price:.8g} is not above entry {entry_reference:.8g}"
            return None, "invalid_stop", detail
        tp1_price = entry_reference - params.tp1_r_multiple * stop_distance
        tp2_price = entry_reference - params.tp2_r_multiple * stop_distance
        detail["reason"] = "all short guardrails passed"
        return (
            Signal(
                symbol=symbol,
                side="short",
                signal_time=signal_time,
                sweep_bar_time=entry.index[sweep_idx],
                confirmation_bar_time=entry.index[confirmation_idx],
                entry_reference=entry_reference,
                swing_high=float(swing_high),
                sweep_high=sweep_extreme,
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
                upper_wick_body_ratio=float(wick_ratio),
                close_position=float(close_position),
            ),
            "signal",
            detail,
        )

    swing_low = swing_low_price[sweep_idx]
    detail["swing_low"] = _optional_float(swing_low)
    if not np.isfinite(swing_low):
        detail["reason"] = f"no confirmed swing low within {params.swing_lookback} bars"
        return None, "no_swing", detail
    swept_or_tested = bool(sweep["low"] < swing_low or sweep["low"] <= swing_low + proximity)
    detail["swept_or_tested"] = swept_or_tested
    if not swept_or_tested or sweep["close"] <= swing_low:
        detail["reason"] = (
            f"sweep low {sweep['low']:.8g} did not clear swing low "
            f"{swing_low:.8g} (proximity {proximity:.8g}); close "
            f"{sweep['close']:.8g} must be above the swing"
        )
        return None, "rejected_sweep", detail
    geometry_ok, lower_wick, body, close_position = _rejection_geometry_long(
        float(sweep["open"]),
        float(sweep["high"]),
        float(sweep["low"]),
        float(sweep["close"]),
        params,
    )
    wick_ratio = lower_wick / max(body, 1e-12)
    close_limit = params.close_position_min - params.close_position_tolerance
    detail.update(
        {
            "lower_wick": float(lower_wick),
            "body": float(body),
            "wick_body_ratio": float(wick_ratio),
            "wick_body_ratio_required": params.lower_wick_body_mult,
            "close_position": float(close_position),
            "close_position_min": params.close_position_min,
            "close_position_limit": close_limit,
            "geometry_ok": geometry_ok,
        }
    )
    if not geometry_ok:
        failures = []
        if wick_ratio < params.lower_wick_body_mult:
            failures.append(
                f"lower_wick_body_ratio {wick_ratio:.4f} < {params.lower_wick_body_mult:.4f}"
            )
        if close_position < close_limit:
            failures.append(
                f"close_position {close_position:.4f} < {close_limit:.4f} "
                f"(min {params.close_position_min:.4f})"
            )
        detail["reason"] = "; ".join(failures)
        return None, "failed_suppression", detail
    confirmation_ok, sweep_ratio, confirmation_ratio = _confirmation_ok_long(
        sweep, confirmation, params
    )
    detail.update(
        {
            "sweep_volume_ratio": float(sweep_ratio),
            "confirmation_volume_ratio": float(confirmation_ratio),
            "confirmation_bullish": bool(confirmation["close"] > confirmation["open"]),
            "confirmation_high": float(confirmation["high"]),
            "confirmation_mode": params.long_confirmation_mode,
            "sweep_volume_mult": params.sweep_volume_mult,
            "break_high_volume_mult": params.break_high_volume_mult,
        }
    )
    if not confirmation_ok:
        failures = []
        if not (np.isfinite(sweep_ratio) and sweep_ratio >= params.sweep_volume_mult):
            failures.append(
                f"sweep_volume_ratio {sweep_ratio:.4f} < {params.sweep_volume_mult:.4f}"
            )
        if not bool(confirmation["close"] > confirmation["open"]):
            failures.append(
                f"confirmation close {confirmation['close']:.8g} is not "
                f"above its open {confirmation['open']:.8g}"
            )
        if params.long_confirmation_mode in ("break_high", "either") and not (
            np.isfinite(confirmation_ratio)
            and confirmation_ratio >= params.break_high_volume_mult
            and confirmation["high"] > sweep["high"]
        ):
            failures.append(
                f"confirmation_volume_ratio {confirmation_ratio:.4f} or "
                f"high {confirmation['high']:.8g} failed the break-high guard "
                f"(needs >= {params.break_high_volume_mult:.4f} and "
                f"> {sweep['high']:.8g})"
            )
        detail["reason"] = "; ".join(failures)
        return None, "failed_confirmation", detail
    sweep_extreme = float(min(sweep["low"], swing_low))
    stop_price = sweep_extreme - params.stop_atr_buffer * candle_atr
    stop_distance = entry_reference - stop_price
    detail.update(
        {
            "sweep_extreme": sweep_extreme,
            "stop_price": float(stop_price),
            "stop_distance": float(stop_distance),
        }
    )
    if stop_distance <= 0:
        detail["reason"] = f"stop {stop_price:.8g} is not below entry {entry_reference:.8g}"
        return None, "invalid_stop", detail
    tp1_price = entry_reference + params.tp1_r_multiple * stop_distance
    tp2_price = entry_reference + params.tp2_r_multiple * stop_distance
    detail["reason"] = "all long guardrails passed"
    return (
        Signal(
            symbol=symbol,
            side="long",
            signal_time=signal_time,
            sweep_bar_time=entry.index[sweep_idx],
            confirmation_bar_time=entry.index[confirmation_idx],
            entry_reference=entry_reference,
            swing_high=0.0,
            sweep_high=float(sweep["high"]),
            sweep_low=sweep_extreme,
            atr=candle_atr,
            stop_price=float(stop_price),
            stop_distance=float(stop_distance),
            tp1_price=float(tp1_price),
            tp2_price=float(tp2_price),
            confirmation_mode=params.long_confirmation_mode,
            sweep_volume_ratio=float(sweep_ratio),
            confirmation_volume_ratio=float(confirmation_ratio),
            body=float(body),
            lower_wick=float(lower_wick),
            lower_wick_body_ratio=float(wick_ratio),
            swing_low=float(swing_low),
            close_position=float(close_position),
        ),
        "signal",
        detail,
    )


def detect_signals(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    params: StrategyParams,
    *,
    symbol: str = "",
    telemetry: FunnelCounters | None = None,
    latest_only: bool = False,
    telemetry_from: pd.Timestamp | None = None,
    sides: Sequence[Side] = ("short",),
    diagnostics_sink: list[dict[str, object]] | None = None,
) -> list[Signal]:
    """Detect confirmed short and/or long signals on closed candles.

    Both sides share the 1H EMA regime check: shorts are eligible below the 1H
    EMA(200), longs above it. Because those filters are mutually exclusive, one
    confirmation candle records at most one funnel outcome.
    """

    requested = tuple(dict.fromkeys(sides))
    if not requested:
        raise ValueError("at least one side must be requested")
    entry = prepare_entry_frame(df_15m, params)
    htf = prepare_htf_frame(df_1h, params)
    entry = align_htf_trend(entry, htf, entry_delta=params.entry_delta)

    swing_high_price, _ = swing_context(
        entry["high"],
        lookback=params.swing_lookback,
        left=params.pivot_left,
        right=params.pivot_right,
    )
    swing_low_price, _ = swing_low_context(
        entry["low"],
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
        if diagnostics_sink is not None:
            diagnostics_sink.append(
                {
                    "symbol": symbol,
                    "outcome": "insufficient_data",
                    "reason": (
                        f"only {len(entry)} closed candles; {minimum_index} required "
                        "for ATR/volume/pivot warm-up"
                    ),
                }
            )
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
        confirmation = entry.iloc[confirmation_idx]
        eligible: list[Side] = []
        if "short" in requested and bool(confirmation["htf_bearish"]):
            eligible.append("short")
        if "long" in requested and bool(confirmation["htf_bullish"]):
            eligible.append("long")
        if not eligible:
            record("rejected_htf")
            if diagnostics_sink is not None:
                htf_close = _optional_float(confirmation.get("htf_close"))
                htf_ema = _optional_float(confirmation.get("htf_ema"))
                diagnostics_sink.append(
                    {
                        "symbol": symbol,
                        "outcome": "rejected_htf",
                        "reason": (
                            f"1H close {htf_close} is not on the requested side of "
                            f"EMA{params.htf_ema_period} {htf_ema}; "
                            f"sides={list(requested)}"
                        ),
                        "side": None,
                        "confirmation_bar_time": str(entry.index[confirmation_idx]),
                        "htf_close": htf_close,
                        "htf_ema": htf_ema,
                    }
                )
            continue
        for side in eligible:
            signal, outcome, detail = _evaluate_side_at(
                entry,
                confirmation_idx,
                side,
                params,
                symbol,
                swing_high_price,
                swing_low_price,
            )
            record(outcome)
            if diagnostics_sink is not None:
                diagnostics_sink.append({**detail, "outcome": outcome})
            if signal is not None:
                signals.append(signal)
    return signals


def latest_confirmed_signal(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    params: StrategyParams,
    *,
    symbol: str = "",
    telemetry: FunnelCounters | None = None,
    sides: Sequence[Side] = ("short",),
    diagnostics_sink: list[dict[str, object]] | None = None,
) -> Signal | None:
    """Return the newest confirmed signal across the requested sides."""

    if len(df_15m) < 3:
        if telemetry is not None:
            telemetry.record_outcome("insufficient_data", symbol=symbol)
        if diagnostics_sink is not None:
            diagnostics_sink.append(
                {
                    "symbol": symbol,
                    "outcome": "insufficient_data",
                    "reason": f"only {len(df_15m)} closed candles",
                }
            )
        return None
    signals = detect_signals(
        df_15m,
        df_1h,
        params,
        symbol=symbol,
        telemetry=telemetry,
        latest_only=True,
        sides=sides,
        diagnostics_sink=diagnostics_sink,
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
