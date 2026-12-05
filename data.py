"""Historical OHLCV loading and optional ccxt download helpers.

Data layout
-----------
The backtester accepts either of these layouts for each symbol::

    <data_dir>/<SYMBOL_SAFE>/15m.csv
    <data_dir>/<SYMBOL_SAFE>/1h.parquet
    <data_dir>/<SYMBOL_SAFE>_15m.csv
    <data_dir>/<SYMBOL_SAFE>_1h.parquet

where ``SYMBOL_SAFE`` replaces ``/`` and ``:`` with ``_`` (for example
``BTC_USDT_USDT``).  CSV files may contain a ``timestamp`` column or a datetime
index.  Timestamps are interpreted as UTC when naive.

``python data.py --fetch`` downloads and stores the two timeframes with the
ccxt synchronous client.  Public OHLCV needs no API key.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from strategy import DataValidationError, normalize_ohlcv

TIMEFRAME_MS = {"15m": 15 * 60 * 1000, "1h": 60 * 60 * 1000}


def safe_symbol_name(symbol: str) -> str:
    return symbol.replace("/", "_").replace(":", "_").replace(" ", "")


def find_ohlcv_file(data_dir: str | Path, symbol: str, timeframe: str) -> Path:
    """Locate a symbol/timeframe file, raising an actionable error if missing."""

    root = Path(data_dir)
    safe = safe_symbol_name(symbol)
    candidates = [
        root / safe / f"{timeframe}.parquet",
        root / safe / f"{timeframe}.csv",
        root / f"{safe}_{timeframe}.parquet",
        root / f"{safe}_{timeframe}.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    formatted = "\n".join(f"  {path}" for path in candidates)
    raise FileNotFoundError(
        f"No OHLCV file for {symbol} {timeframe}. Expected one of:\n{formatted}\n"
        "Use --fetch to download data or place a CSV/Parquet file at one of these paths."
    )


def read_ohlcv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        try:
            frame = pd.read_parquet(path)
        except ImportError as exc:
            raise RuntimeError(
                "Reading Parquet requires pyarrow or fastparquet. Install pyarrow or use CSV input."
            ) from exc
    else:
        raise ValueError(f"Unsupported OHLCV file type: {path.suffix}")

    if "timestamp" not in frame.columns and not isinstance(frame.index, pd.DatetimeIndex):
        # Common alternative column names.
        for name in ("time", "datetime", "date", "open_time"):
            if name in frame.columns:
                frame = frame.rename(columns={name: "timestamp"})
                break
    return normalize_ohlcv(frame, name=str(path))


def load_ohlcv(
    data_dir: str | Path,
    symbol: str,
    timeframe: str,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    path = find_ohlcv_file(data_dir, symbol, timeframe)
    frame = read_ohlcv(path)
    if start is not None:
        frame = frame.loc[frame.index >= _utc(start)]
    if end is not None:
        frame = frame.loc[frame.index <= _utc(end)]
    if frame.empty:
        raise DataValidationError(f"{path} has no rows in the requested range")
    return frame


def write_ohlcv(path: str | Path, frame: pd.DataFrame) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = normalize_ohlcv(frame, name=str(path))
    if path.suffix.lower() == ".csv":
        output.to_csv(path, index=True, index_label="timestamp")
    elif path.suffix.lower() == ".parquet":
        try:
            output.to_parquet(path)
        except ImportError as exc:
            raise RuntimeError(
                "Writing Parquet requires pyarrow. Use a .csv path instead."
            ) from exc
    else:
        raise ValueError(f"Unsupported OHLCV file type: {path.suffix}")
    return path


def fetch_ohlcv_history(
    *,
    exchange_id: str,
    symbol: str,
    timeframe: str,
    since: datetime,
    until: datetime | None = None,
    limit: int = 1_000,
) -> pd.DataFrame:
    """Download paginated historical OHLCV with the synchronous ccxt client."""

    import ccxt

    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    end = _utc(until) if until is not None else datetime.now(UTC)
    cursor = int(_utc(since).timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    if cursor >= end_ms:
        raise ValueError("since must be before until")

    exchange = getattr(ccxt, exchange_id)(
        {
            "enableRateLimit": True,
            "timeout": 30_000,
            "options": {"defaultType": "swap"},
        }
    )
    rows: list[list[float]] = []
    try:
        exchange.load_markets()
        if symbol not in exchange.markets:
            raise ValueError(f"{symbol} is not available on {exchange_id}")
        while cursor < end_ms:
            batch = exchange.fetch_ohlcv(symbol, timeframe, since=cursor, limit=limit)
            if not batch:
                break
            rows.extend(batch)
            last_timestamp = int(batch[-1][0])
            next_cursor = last_timestamp + TIMEFRAME_MS[timeframe]
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if cursor >= end_ms:
                break
            time.sleep((exchange.rateLimit or 200) / 1000.0)
    finally:
        exchange.close()

    if not rows:
        raise DataValidationError(f"No historical data returned for {symbol}")
    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    frame = frame.set_index("timestamp")
    frame = frame.loc[(frame.index >= _utc(since)) & (frame.index <= end)]
    return normalize_ohlcv(frame, name=f"{symbol} {timeframe}")


def fetch_and_store(
    *,
    data_dir: str | Path,
    exchange_id: str,
    symbols: Iterable[str],
    timeframes: Iterable[str] = ("15m", "1h"),
    since: datetime,
    until: datetime | None = None,
) -> list[Path]:
    paths: list[Path] = []
    for symbol in symbols:
        safe = safe_symbol_name(symbol)
        for timeframe in timeframes:
            frame = fetch_ohlcv_history(
                exchange_id=exchange_id,
                symbol=symbol,
                timeframe=timeframe,
                since=since,
                until=until,
            )
            path = Path(data_dir) / safe / f"{timeframe}.csv"
            write_ohlcv(path, frame)
            paths.append(path)
    return paths


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OHLCV data helper")
    parser.add_argument("--fetch", action="store_true", help="download from ccxt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--exchange", default="bybit")
    parser.add_argument(
        "--symbols",
        default="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT",
    )
    parser.add_argument("--timeframes", default="15m,1h")
    parser.add_argument("--since", required=True, help="ISO date/time, UTC if naive")
    parser.add_argument("--until", default=None)
    args = parser.parse_args(argv)
    if not args.fetch:
        parser.print_help()
        return 0
    try:
        since = pd.Timestamp(args.since, tz="UTC").to_pydatetime()
        until = pd.Timestamp(args.until, tz="UTC").to_pydatetime() if args.until else None
    except ValueError as exc:
        print(f"Invalid --since/--until date: {exc}", file=sys.stderr)
        return 2
    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
    timeframes = [item.strip() for item in args.timeframes.split(",") if item.strip()]
    paths = fetch_and_store(
        data_dir=args.data_dir,
        exchange_id=args.exchange,
        symbols=symbols,
        timeframes=timeframes,
        since=since,
        until=until,
    )
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
