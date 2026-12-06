"""Async ccxt execution layer for Bybit USDT perpetuals.

Key safety properties
---------------------
* Demo mode uses Bybit's *demo trading* host (``api-demo.bybit.com``) via
  ``enableDemoTrading(True)``, not the older Bybit testnet host.  If the installed
  ccxt predates that method, the executor can explicitly fall back to testnet
  only when ``DEMO_FALLBACK_TO_TESTNET=true``; the chosen host is logged.
* Live mode requires ``CONFIRM_LIVE_TRADING=true`` at both config validation and
  executor construction.
* Reads and cancellations retry transient errors and rate limits with backoff.
  Order creation is *not* blindly retried after an ambiguous network error; it
  uses a deterministic client order ID and attempts to recover the order state
  to avoid duplicate positions or stops.
* Protective orders are placed immediately after an entry fill.  If the initial
  stop cannot be placed, the caller must flatten the position; the runtime does
  exactly that.
"""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, TypeVar

import pandas as pd

try:  # Keep import errors readable if dependencies are missing.
    import ccxt.async_support as ccxt_async
except Exception as exc:  # pragma: no cover - exercised only on bad installs
    ccxt_async = None  # type: ignore[assignment]
    _CCXT_IMPORT_ERROR: Exception | None = exc
else:
    _CCXT_IMPORT_ERROR = None

from alerts import AlertManager, log_event
from config import Settings
from risk_manager import (
    MarketConstraints,
    Side,
    floor_to_step,
    normalized_stop_for_side,
)
from state_store import (
    BOT_CLIENT_ORDER_PREFIX,
    OrderSnapshot,
    PositionSnapshot,
)

T = TypeVar("T")


class ExecutorError(RuntimeError):
    """Base executor failure."""


class ExchangeSafetyError(ExecutorError):
    """Raised when demo/live safeguards fail."""


class OrderStateUnknown(ExecutorError):
    """A create-order request timed out and its exchange state is ambiguous."""


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    equity: float
    available: float
    total: float
    currency: str = "USDT"


@dataclass
class EntryFill:
    filled_qty: float = 0.0
    average_price: float = 0.0
    order_ids: list[str] = field(default_factory=list)
    used_market: bool = False
    fee: float = 0.0
    client_order_id: str = ""
    partial: bool = False
    limit_timed_out: bool = False

    @property
    def filled(self) -> bool:
        return self.filled_qty > 0 and self.average_price > 0


@dataclass(frozen=True, slots=True)
class OrderFill:
    order_id: str
    status: str
    filled: float
    average: float | None
    fee: float
    raw: dict[str, Any]
    fee_kind: str | None = None


class BybitExecutor:
    """Thin, defensive wrapper around ``ccxt.async_support``."""

    def __init__(self, settings: Settings, alerts: AlertManager):
        if ccxt_async is None:  # pragma: no cover
            raise ExecutorError(f"ccxt.async_support could not be imported: {_CCXT_IMPORT_ERROR}")
        self.settings = settings
        self.alerts = alerts
        self.exchange: Any = None
        self.effective_mode = settings.trading_mode
        self.constraints: dict[str, MarketConstraints] = {}
        self.equity: AccountSnapshot | None = None
        self.unified_account: bool | None = None
        self.isolated_margin_enforced: bool | None = None
        self.margin_mode_warning: str | None = None
        self.position_mode_verified: bool | None = None
        self.position_mode_api_unsupported = False
        self._position_mode_checked = False
        self._position_mode_no_positions_logged = False

    # ------------------------------------------------------------- lifecycle
    async def connect(self) -> None:
        if self.settings.trading_mode == "live":
            if not self.settings.confirm_live_trading:
                raise ExchangeSafetyError(
                    "live mode requires CONFIRM_LIVE_TRADING=true; refusing to connect"
                )
        if self.settings.trading_mode not in ("demo", "live"):
            raise ExchangeSafetyError("the async executor only runs in demo or live mode")

        exchange_class = getattr(ccxt_async, self.settings.exchange_id)
        config: dict[str, Any] = {
            "apiKey": self.settings.api_key.get_secret_value() if self.settings.api_key else "",
            "secret": self.settings.api_secret.get_secret_value()
            if self.settings.api_secret
            else "",
            "enableRateLimit": True,
            "timeout": 30_000,
            "options": {
                "defaultType": "swap",
                "adjustForTimeDifference": True,
                "recvWindow": self.settings.recv_window_ms,
            },
        }
        self.exchange = exchange_class(config)

        if self.settings.trading_mode == "demo":
            await self._enable_demo_endpoint()
        else:
            self._assert_not_demo_endpoint()
            log_event(
                self.alerts.logger,
                "live_mode_enabled",
                "LIVE TRADING MODE IS ENABLED",
                level=50,
                confirm_live_trading=True,
            )

        await self._with_retries(self.exchange.load_markets, "load_markets")
        self._validate_markets()
        await self._read_balance()
        log_event(
            self.alerts.logger,
            "exchange_connected",
            "exchange connection established",
            mode=self.effective_mode,
            endpoint=self._api_endpoint_summary(),
            equity=self.equity.equity,
            available=self.equity.available,
        )

    async def close(self) -> None:
        if self.exchange is not None:
            try:
                await self.exchange.close()
            finally:
                self.exchange = None

    async def _enable_demo_endpoint(self) -> None:
        """Enable Bybit demo trading and verify the actual endpoint."""

        exchange = self.exchange
        enable = getattr(exchange, "enableDemoTrading", None)
        if enable is None:
            enable = getattr(exchange, "enable_demo_trading", None)

        if callable(enable):
            try:
                enable(True)
            except Exception as exc:
                log_event(
                    self.alerts.logger,
                    "demo_enable_failed",
                    "ccxt could not enable Bybit demo trading",
                    level=30,
                    error=str(exc),
                )
                if not self.settings.demo_fallback_to_testnet:
                    raise ExchangeSafetyError(
                        "Bybit demo trading is unavailable and fallback is disabled"
                    ) from exc
                await self._fallback_to_testnet()
                return
            if self._is_demo_endpoint():
                self.effective_mode = "demo"
                log_event(
                    self.alerts.logger,
                    "demo_endpoint_verified",
                    "Bybit demo trading endpoint verified",
                    endpoint=self._api_endpoint_summary(),
                )
                return
            if not self.settings.demo_fallback_to_testnet:
                raise ExchangeSafetyError(
                    "enableDemoTrading(True) did not select api-demo.bybit.com"
                )
            log_event(
                self.alerts.logger,
                "demo_endpoint_mismatch",
                "demo flag set but demo host was not detected; falling back to testnet",
                level=30,
                endpoint=self._api_endpoint_summary(),
            )
            await self._fallback_to_testnet()
            return

        if not self.settings.demo_fallback_to_testnet:
            raise ExchangeSafetyError(
                "installed ccxt lacks enableDemoTrading and fallback is disabled; "
                "upgrade ccxt to use Bybit Demo Trading"
            )
        log_event(
            self.alerts.logger,
            "demo_method_missing",
            "installed ccxt has no enableDemoTrading; using Bybit testnet fallback",
            level=30,
        )
        await self._fallback_to_testnet()

    async def _fallback_to_testnet(self) -> None:
        if self._is_testnet_endpoint():
            self.effective_mode = "testnet"
            return
        try:
            self.exchange.set_sandbox_mode(True)
        except Exception as exc:
            raise ExchangeSafetyError(
                "could not enable Bybit demo trading or its testnet fallback"
            ) from exc
        if not self._is_testnet_endpoint():
            raise ExchangeSafetyError(
                "sandbox mode was set but api-testnet.bybit.com was not selected"
            )
        self.effective_mode = "testnet"
        log_event(
            self.alerts.logger,
            "testnet_fallback_enabled",
            "Bybit DEMO TRADING IS NOT ACTIVE; using testnet fallback",
            level=30,
            endpoint=self._api_endpoint_summary(),
            warning="testnet is not the same environment as Bybit Demo Trading",
        )

    def _assert_not_demo_endpoint(self) -> None:
        if self._urls_contain("api-demo") or self._urls_contain("api-testnet"):
            raise ExchangeSafetyError(
                "live mode resolved to a demo/test endpoint; refusing to trade"
            )

    def _is_demo_endpoint(self) -> bool:
        return self._urls_contain("api-demo.bybit.com") or self._urls_contain("api-demo")

    def _is_testnet_endpoint(self) -> bool:
        return self._urls_contain("api-testnet.bybit.com") or self._urls_contain("api-testnet")

    def _urls_contain(self, needle: str) -> bool:
        """Check only the *active* API URL, not dormant test/demo templates."""

        active = (self.exchange.urls or {}).get("api")
        return any(needle in url for url in _flatten_url_strings(active))

    def _api_endpoint_summary(self) -> str:
        if self._is_demo_endpoint():
            return "https://api-demo.bybit.com"
        if self._is_testnet_endpoint():
            return "https://api-testnet.bybit.com"
        active = (self.exchange.urls or {}).get("api")
        for url in _flatten_url_strings(active):
            if "://" in url:
                return url
        return "unknown"

    def _validate_markets(self) -> None:
        for symbol in self.settings.symbols:
            try:
                market = self.exchange.market(symbol)
            except Exception as exc:
                raise ExchangeSafetyError(f"market not found: {symbol}") from exc
            if not market.get("swap") or not market.get("linear"):
                raise ExchangeSafetyError(f"{symbol} is not a linear perpetual swap")
            if str(market.get("settle", "")).upper() != "USDT":
                raise ExchangeSafetyError(f"{symbol} is not USDT-settled")
            self.constraints[symbol] = MarketConstraints.from_ccxt_market(market)
        log_event(
            self.alerts.logger,
            "markets_validated",
            "all configured markets are USDT linear perpetuals",
            symbols=self.settings.symbols,
            constraints={
                symbol: {
                    "amount_step": c.amount_step,
                    "price_step": c.price_step,
                    "min_amount": c.min_amount,
                    "min_notional": c.min_notional,
                }
                for symbol, c in self.constraints.items()
            },
        )

    async def prepare_symbols(self) -> None:
        """Set isolated margin and bounded leverage for every configured symbol.

        Bybit's ccxt ``set_margin_mode`` requires lowercase margin modes.  For
        Unified Trading Accounts it is an account-level call; UTA cross or
        portfolio accounts can reject it.  That is logged as a clear warning so
        leverage setup and startup can still complete.
        """

        self.unified_account = await self._detect_unified_account()
        for symbol in self.settings.symbols:
            await self._set_isolated_margin(symbol)
            try:
                await self._with_retries(
                    lambda symbol=symbol: self.exchange.set_leverage(
                        self.settings.max_leverage, symbol
                    ),
                    f"set_leverage({symbol})",
                )
            except Exception as exc:
                if _is_benign_exchange_message(str(exc)):
                    log_event(
                        self.alerts.logger,
                        "leverage_unchanged",
                        "leverage was already configured",
                        symbol=symbol,
                        leverage=self.settings.max_leverage,
                    )
                else:
                    raise ExecutorError(f"could not set leverage for {symbol}: {exc}") from exc

            await self._ensure_one_way_mode(symbol)
        log_event(
            self.alerts.logger,
            "symbol_setup_complete",
            (
                "leverage configured; isolated margin is controlled by the account margin mode"
                if self.margin_mode_warning
                else "isolated margin and leverage configured"
            ),
            leverage=self.settings.max_leverage,
            unified_account=self.unified_account,
            isolated_margin_enforced=self.isolated_margin_enforced,
            margin_mode_warning=self.margin_mode_warning,
        )

    async def _detect_unified_account(self) -> bool | None:
        """Detect UTA once; demo trading is assumed UTA by ccxt itself."""

        detector = getattr(self.exchange, "is_unified_enabled", None)
        if detector is None:
            return None
        try:
            parts = await self._with_retries(detector, "is_unified_enabled")
            unified = (
                bool(parts[0] or parts[1]) if isinstance(parts, (list, tuple)) and parts else None
            )
            log_event(
                self.alerts.logger,
                "account_type_detected",
                "Bybit account type detected",
                unified_account=unified,
            )
            return unified
        except Exception as exc:
            log_event(
                self.alerts.logger,
                "account_type_detection_failed",
                "could not determine whether the Bybit account is a UTA",
                level=30,
                error=str(exc),
            )
            return None

    async def _set_isolated_margin(self, symbol: str) -> None:
        # A UTA margin mode is account-wide; one rejection applies to every
        # configured symbol, so do not repeat the same failing call.
        if self.margin_mode_warning:
            return

        params: dict[str, Any] = {}
        if self.unified_account is False:
            params = {"leverage": str(self.settings.max_leverage)}

        async def apply(margin_params: dict[str, Any]) -> Any:
            return await self._with_retries(
                lambda: self.exchange.set_margin_mode("isolated", symbol, margin_params),
                f"set_margin_mode({symbol})",
            )

        try:
            try:
                await apply(params)
            except Exception as exc:
                # Non-UTA accounts require the leverage parameter for the
                # symbol-level cross/isolate endpoint.
                if self.unified_account is None and _requires_leverage_parameter(exc):
                    params = {"leverage": str(self.settings.max_leverage)}
                    await apply(params)
                else:
                    raise
        except Exception as exc:
            if _is_transport_failure(exc):
                raise
            if _is_margin_mode_unchanged(exc):
                self.isolated_margin_enforced = True
                log_event(
                    self.alerts.logger,
                    "margin_mode_unchanged",
                    "isolated margin was already configured or unchanged",
                    symbol=symbol,
                )
                return
            if _is_uta_margin_mode_error(exc) or (
                self.unified_account is True and _is_margin_related_error(exc)
            ):
                self.isolated_margin_enforced = False
                self.margin_mode_warning = (
                    "Bybit UTA rejected isolated margin mode. Startup continues "
                    "with the account's configured cross/portfolio margin mode; "
                    "per-symbol isolated margin is not enforceable through this "
                    "API for this account. Review the account margin mode in "
                    "Bybit before trading real capital."
                )
                log_event(
                    self.alerts.logger,
                    "margin_mode_uta_unsupported",
                    self.margin_mode_warning,
                    level=30,
                    symbol=symbol,
                    unified_account=self.unified_account,
                    error=str(exc),
                )
                await self.alerts.notify(
                    "margin_mode_warning",
                    self.margin_mode_warning,
                    severity="warning",
                    symbol=symbol,
                    unified_account=self.unified_account,
                    error=str(exc),
                )
                return
            if _is_benign_exchange_message(str(exc)):
                self.isolated_margin_enforced = True
                log_event(
                    self.alerts.logger,
                    "margin_mode_unchanged",
                    "isolated margin was already configured or unchanged",
                    symbol=symbol,
                )
                return
            log_event(
                self.alerts.logger,
                "margin_mode_failed",
                "could not set isolated margin mode",
                level=40,
                symbol=symbol,
                error=str(exc),
            )
            raise

        self.isolated_margin_enforced = True
        log_event(
            self.alerts.logger,
            "margin_mode_isolated",
            "isolated margin mode configured",
            symbol=symbol,
            params=params,
        )

    async def _ensure_one_way_mode(self, symbol: str) -> None:
        if self.position_mode_verified is not None or self._position_mode_checked:
            return

        try:
            mode = await self._with_retries(
                lambda: self.exchange.fetch_position_mode(symbol),
                f"fetch_position_mode({symbol})",
            )
        except Exception as exc:
            if ccxt_async is not None and isinstance(exc, ccxt_async.NotSupported):
                self.position_mode_api_unsupported = True
                log_event(
                    self.alerts.logger,
                    "position_mode_api_unsupported",
                    (
                        "ccxt Bybit does not implement fetchPositionMode(); "
                        "verifying one-way mode from positionIdx instead"
                    ),
                    level=20,
                    symbol=symbol,
                )
                await self._verify_one_way_mode_from_positions(symbol)
                return
            log_event(
                self.alerts.logger,
                "position_mode_check_failed",
                "could not verify one-way position mode",
                level=30,
                symbol=symbol,
                error=str(exc),
            )
            return

        hedged = bool(mode.get("hedged")) if isinstance(mode, dict) else False
        if hedged:
            await self._switch_to_one_way(symbol)
        self.position_mode_verified = True
        self._position_mode_checked = True
        log_event(
            self.alerts.logger,
            "position_mode_verified",
            "one-way position mode verified",
            symbol=symbol,
        )

    async def _verify_one_way_mode_from_positions(self, symbol: str) -> None:
        """Fallback for Bybit, whose ccxt adapter lacks fetchPositionMode().

        Bybit v5 exposes ``positionIdx`` on position rows: 0 is one-way,
        1/2 are hedge-mode legs.  With no open positions there is nothing to
        inspect, so verification is deferred with an INFO log rather than a
        warning for every configured symbol.
        """

        try:
            raw_positions = await self._with_retries(
                lambda: self.exchange.fetch_positions(),
                "fetch_positions_position_mode",
            )
        except Exception as exc:
            log_event(
                self.alerts.logger,
                "position_mode_check_deferred",
                "could not inspect positions for one-way mode verification",
                level=20,
                symbol=symbol,
                error=str(exc),
            )
            return

        configured = set(self.settings.symbols)
        open_positions = [
            position
            for position in raw_positions or []
            if _safe_float(position.get("contracts")) > 0
            and str(position.get("symbol") or "") in configured
        ]
        if not open_positions:
            self._position_mode_checked = True
            if not self._position_mode_no_positions_logged:
                self._position_mode_no_positions_logged = True
                log_event(
                    self.alerts.logger,
                    "position_mode_unverified_no_positions",
                    (
                        "no open positions; one-way mode verification deferred "
                        "until the account holds a position"
                    ),
                    level=20,
                )
            return

        position_indices = [_position_index(position) for position in open_positions]
        known_indices = [index for index in position_indices if index is not None]
        if not known_indices:
            self._position_mode_checked = True
            log_event(
                self.alerts.logger,
                "position_mode_unverified",
                "position rows did not include positionIdx; cannot verify one-way mode",
                level=20,
                symbol=symbol,
            )
            return

        if any(index != 0 for index in known_indices):
            await self._switch_to_one_way(symbol)
        self.position_mode_verified = True
        self._position_mode_checked = True
        log_event(
            self.alerts.logger,
            "position_mode_verified_from_positions",
            "one-way position mode verified via positionIdx",
            symbol=symbol,
            position_indices=known_indices,
        )

    async def _switch_to_one_way(self, symbol: str) -> None:
        try:
            await self._with_retries(
                lambda: self.exchange.set_position_mode(False, symbol),
                f"set_position_mode({symbol})",
            )
            log_event(
                self.alerts.logger,
                "position_mode_set_one_way",
                "switched account to one-way position mode",
                symbol=symbol,
            )
        except Exception as exc:
            raise ExecutorError(
                f"{symbol} is in hedge mode and could not be switched to one-way mode: {exc}"
            ) from exc

    # ---------------------------------------------------------------- account
    async def _read_balance(self) -> AccountSnapshot:
        balance = await self._with_retries(self.exchange.fetch_balance, "fetch_balance")
        usdt = balance.get("USDT") or {}
        total = _safe_float(usdt.get("total"))
        free = _safe_float(usdt.get("free"))

        info = balance.get("info") or {}
        info_equity = _extract_unified_equity(info)
        if info_equity is not None and info_equity > 0:
            total = info_equity
        info_available = _extract_unified_available(info)
        if info_available is not None and info_available > 0:
            free = max(free, info_available)
        if total <= 0 and free <= 0:
            raise ExecutorError("USDT balance is zero or unavailable")
        self.equity = AccountSnapshot(
            equity=max(total, free),
            available=free if free > 0 else total,
            total=total if total > 0 else free,
        )
        return self.equity

    async def account_snapshot(self) -> AccountSnapshot:
        return await self._read_balance()

    async def fetch_ticker_price(self, symbol: str) -> float:
        ticker = await self._with_retries(
            lambda: self.exchange.fetch_ticker(symbol), f"fetch_ticker({symbol})"
        )
        price = _safe_float(ticker.get("last") or ticker.get("close"))
        if price <= 0:
            raise ExecutorError(f"invalid ticker price for {symbol}")
        return price

    # ------------------------------------------------------------------ OHLCV
    async def fetch_closed_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        *,
        limit: int,
        now: datetime | None = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV and remove any candle that is not closed yet."""

        rows = await self._with_retries(
            lambda: self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit),
            f"fetch_ohlcv({symbol},{timeframe})",
        )
        if not rows:
            raise ExecutorError(f"no OHLCV returned for {symbol} {timeframe}")
        frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
        frame = frame.set_index("timestamp")
        from strategy import closed_candles

        current = now or datetime.now(UTC)
        frame = closed_candles(frame, timeframe, current)
        if frame.empty:
            raise ExecutorError(f"no closed candles for {symbol} {timeframe}")
        return frame

    # --------------------------------------------------------------- orders
    def amount_to_precision(self, symbol: str, qty: float) -> float:
        value = self.exchange.amount_to_precision(symbol, qty)
        return float(value)

    def price_to_precision(self, symbol: str, price: float) -> float:
        value = self.exchange.price_to_precision(symbol, price)
        return float(value)

    def normalize_stop(self, symbol: str, stop_price: float, side: Side = "short") -> float:
        constraints = self.constraints[symbol]
        rounded = normalized_stop_for_side(stop_price, constraints.price_step, side)
        precise = self.price_to_precision(symbol, rounded)
        if side == "short" and precise + constraints.price_step * 1e-9 < rounded:
            # Never let tick rounding make a short's stop tighter than intended.
            precise = self.price_to_precision(symbol, rounded + constraints.price_step)
        if side == "long" and precise > rounded + constraints.price_step * 1e-9:
            # A long stop must remain below the intended level.
            precise = self.price_to_precision(symbol, rounded - constraints.price_step)
        return precise

    async def create_post_only_entry(
        self,
        *,
        symbol: str,
        qty: float,
        intended_price: float,
        limit_price: float,
        side: Side = "short",
    ) -> EntryFill:
        """Place a post-only entry, then optionally complete with guarded market exposure.

        A short sells just below the signal close and waits for price to trade
        below that limit (making the resting sell a valid maker). A long buys
        just above the signal close and waits for price to trade above it before
        placing the resting buy below the market.
        """

        constraints = self.constraints[symbol]
        order_side = "sell" if side == "short" else "buy"
        qty = floor_to_step(qty, constraints.amount_step)
        if qty < constraints.min_amount:
            raise ExecutorError(f"entry quantity {qty} is below minimum {constraints.min_amount}")
        qty = self.amount_to_precision(symbol, qty)
        if qty <= 0:
            raise ExecutorError("entry quantity rounds to zero")

        limit = self.price_to_precision(symbol, limit_price)
        client_id = make_client_order_id("ent")
        deadline = time.monotonic() + self.settings.post_only_timeout_seconds
        fill = EntryFill(client_order_id=client_id)
        order_id = ""

        # A post-only SELL must rest at or above the market; a post-only BUY
        # must rest at or below it. Wait for the tick that makes the planned
        # limit a valid maker price.
        while time.monotonic() < deadline:
            current = await self.fetch_ticker_price(symbol)
            if side == "short" and current >= limit:
                await asyncio.sleep(min(1.0, max(0.2, self.settings.order_poll_interval_seconds)))
                continue
            if side == "long" and current <= limit:
                await asyncio.sleep(min(1.0, max(0.2, self.settings.order_poll_interval_seconds)))
                continue
            try:
                order = await self._create_order_safe(
                    symbol=symbol,
                    order_type="limit",
                    side=order_side,
                    amount=qty,
                    price=limit,
                    params={
                        "postOnly": True,
                        "reduceOnly": False,
                        "clientOrderId": client_id,
                    },
                )
            except Exception as exc:
                # A fast tick can still make the order marketable between the
                # price check and submission.  Retry until the deadline.
                if "post" in str(exc).lower() or "reject" in str(exc).lower():
                    await asyncio.sleep(0.5)
                    continue
                raise
            order_id = str(order.get("id") or "")
            fill = await self._await_entry_fill(
                order_id,
                symbol,
                qty,
                limit,
                timeout=max(0.1, deadline - time.monotonic()),
            )
            break
        if not order_id:
            fill.limit_timed_out = True
        if fill.filled_qty > 0 and not fill.partial:
            return fill

        remaining = max(0.0, qty - fill.filled_qty)
        current = await self.fetch_ticker_price(symbol)
        deviation = abs(current - intended_price) / intended_price
        if deviation > self.settings.max_slippage_pct:
            await self.alerts.notify(
                "entry_aborted",
                "post-only entry missed and price moved beyond slippage guard",
                severity="warning",
                symbol=symbol,
                intended_price=intended_price,
                current_price=current,
                deviation_pct=deviation,
                max_slippage_pct=self.settings.max_slippage_pct,
                already_filled=fill.filled_qty,
            )
            return (
                fill
                if fill.filled_qty > 0
                else EntryFill(
                    client_order_id=client_id,
                    limit_timed_out=fill.limit_timed_out,
                )
            )

        if remaining <= 0:
            return fill
        await self.alerts.notify(
            "entry_market_fallback",
            "post-only entry not filled; using market entry within slippage guard",
            severity="warning",
            symbol=symbol,
            intended_price=intended_price,
            current_price=current,
            deviation_pct=deviation,
            remaining_qty=remaining,
        )
        market_client_id = make_client_order_id("mkt")
        market_order = await self._create_order_safe(
            symbol=symbol,
            order_type="market",
            side=order_side,
            amount=self.amount_to_precision(symbol, remaining),
            price=None,
            params={"reduceOnly": False, "clientOrderId": market_client_id},
        )
        market_id = str(market_order.get("id") or "")
        final = await self._wait_order(market_id, symbol, timeout=15.0)
        average = _order_average(final)
        filled = _order_filled(final)
        if filled <= 0 or average is None:
            if fill.filled_qty > 0:
                return fill
            raise ExecutorError(f"market fallback did not fill for {symbol}")
        total_qty = fill.filled_qty + filled
        combined_average = ((fill.average_price * fill.filled_qty) + (average * filled)) / total_qty
        return EntryFill(
            filled_qty=total_qty,
            average_price=combined_average,
            order_ids=[*fill.order_ids, market_id],
            used_market=True,
            fee=fill.fee + _order_fee(final),
            client_order_id=client_id,
            partial=False,
            limit_timed_out=fill.limit_timed_out,
        )

    async def create_post_only_short(
        self,
        *,
        symbol: str,
        qty: float,
        intended_price: float,
        limit_price: float,
    ) -> EntryFill:
        return await self.create_post_only_entry(
            symbol=symbol,
            qty=qty,
            intended_price=intended_price,
            limit_price=limit_price,
            side="short",
        )

    async def create_post_only_long(
        self,
        *,
        symbol: str,
        qty: float,
        intended_price: float,
        limit_price: float,
    ) -> EntryFill:
        return await self.create_post_only_entry(
            symbol=symbol,
            qty=qty,
            intended_price=intended_price,
            limit_price=limit_price,
            side="long",
        )

    async def _await_entry_fill(
        self,
        order_id: str,
        symbol: str,
        requested_qty: float,
        limit: float,
        *,
        timeout: float | None = None,
    ) -> EntryFill:
        if not order_id:
            raise ExecutorError("exchange did not return an entry order id")
        deadline = time.monotonic() + (
            timeout if timeout is not None else self.settings.post_only_timeout_seconds
        )
        last: dict[str, Any] | None = None
        timed_out = True
        while time.monotonic() < deadline:
            last = await self.fetch_order_safe(order_id, symbol)
            if last is None:
                await asyncio.sleep(self.settings.order_poll_interval_seconds)
                continue
            status = str(last.get("status") or "").lower()
            filled = _order_filled(last)
            if status in ("closed", "filled") or (
                filled >= requested_qty - max(requested_qty * 1e-9, 1e-12) and filled > 0
            ):
                average = _order_average(last)
                if filled <= 0:
                    return EntryFill(order_ids=[order_id])
                if average is None:
                    raise ExecutorError(f"entry order {order_id} filled without a price")
                return EntryFill(
                    filled_qty=filled,
                    average_price=average,
                    order_ids=[order_id],
                    used_market=False,
                    fee=_order_fee(last),
                    client_order_id=str(last.get("clientOrderId") or ""),
                    partial=filled < requested_qty,
                )
            if status in ("canceled", "cancelled", "expired", "rejected"):
                timed_out = False
                break
            await asyncio.sleep(self.settings.order_poll_interval_seconds)

        # Cancel the resting remainder, then re-read for a final partial fill.
        await self.cancel_order_safe(order_id, symbol)
        last = await self.fetch_order_safe(order_id, symbol)
        filled = _order_filled(last) if last else 0.0
        average = _order_average(last) if last else None
        if filled > 0 and average is not None:
            remaining = max(0.0, requested_qty - filled)
            if remaining <= 0:
                return EntryFill(
                    filled_qty=filled,
                    average_price=average,
                    order_ids=[order_id],
                    used_market=False,
                    fee=_order_fee(last or {}),
                    partial=False,
                )
            # A partial fill already created exposure.  The runtime will protect
            # it; the remaining quantity is handled by the guarded fallback.
            return EntryFill(
                filled_qty=filled,
                average_price=average,
                order_ids=[order_id],
                used_market=False,
                fee=_order_fee(last or {}),
                partial=True,
                limit_timed_out=timed_out,
            )
        return EntryFill(
            order_ids=[order_id] if order_id else [],
            limit_timed_out=timed_out,
        )

    async def place_stop_loss(
        self,
        *,
        symbol: str,
        qty: float,
        stop_price: float,
        client_id: str | None = None,
        side: Side = "short",
    ) -> dict[str, Any]:
        constraints = self.constraints[symbol]
        qty = self.amount_to_precision(symbol, floor_to_step(qty, constraints.amount_step))
        stop = self.normalize_stop(symbol, stop_price, side)
        return await self._create_order_safe(
            symbol=symbol,
            order_type="market",
            side="buy" if side == "short" else "sell",
            amount=qty,
            price=None,
            params={
                "stopLossPrice": stop,
                "reduceOnly": True,
                "triggerBy": self.settings.trigger_by,
                "clientOrderId": client_id or make_client_order_id("sl"),
            },
        )

    async def place_take_profit(
        self,
        *,
        symbol: str,
        qty: float,
        price: float,
        client_id: str | None = None,
        side: Side = "short",
    ) -> dict[str, Any]:
        constraints = self.constraints[symbol]
        qty = self.amount_to_precision(symbol, floor_to_step(qty, constraints.amount_step))
        target = self.price_to_precision(symbol, price)
        return await self._create_order_safe(
            symbol=symbol,
            order_type="limit",
            side="buy" if side == "short" else "sell",
            amount=qty,
            price=target,
            params={
                "reduceOnly": True,
                "clientOrderId": client_id or make_client_order_id("tp"),
            },
        )

    async def cancel_order_safe(self, order_id: str | None, symbol: str) -> bool:
        if not order_id:
            return False
        try:
            await self._with_retries(
                lambda: self.exchange.cancel_order(order_id, symbol),
                f"cancel_order({order_id})",
            )
            return True
        except Exception as exc:
            text = str(exc).lower()
            if "not found" in text or "already" in text or "closed" in text:
                return False
            log_event(
                self.alerts.logger,
                "cancel_failed",
                "order cancellation failed",
                level=30,
                order_id=order_id,
                symbol=symbol,
                error=str(exc),
            )
            return False

    async def cancel_pending_entry_orders(self, symbols: list[str] | None = None) -> list[str]:
        """Cancel bot-owned, non-reduce-only entry orders on either side.

        Protective stops and take-profits are deliberately left intact when the
        kill-switch only halts new entries.
        """

        cancelled: list[str] = []
        for symbol in symbols or self.settings.symbols:
            orders = await self.fetch_open_orders(symbol)
            for order in orders:
                if order.id in cancelled or not order.is_open:
                    continue
                if not (order.client_order_id or "").startswith(BOT_CLIENT_ORDER_PREFIX):
                    continue
                if order.reduce_only:
                    continue
                if await self.cancel_order_safe(order.id, symbol):
                    cancelled.append(order.id)
        return cancelled

    async def cancel_bot_orders(
        self, symbol: str, *, keep_ids: set[str] | None = None
    ) -> list[str]:
        keep = keep_ids or set()
        cancelled: list[str] = []
        orders = await self.fetch_open_orders(symbol)
        for order in orders:
            if order.id in keep:
                continue
            if not (order.client_order_id or "").startswith(BOT_CLIENT_ORDER_PREFIX):
                continue
            if await self.cancel_order_safe(order.id, symbol):
                cancelled.append(order.id)
        return cancelled

    async def cancel_all_bot_orders(self, symbols: list[str] | None = None) -> list[str]:
        cancelled: list[str] = []
        for symbol in symbols or self.settings.symbols:
            cancelled.extend(await self.cancel_bot_orders(symbol))
        return cancelled

    async def market_close(self, symbol: str, qty: float | None = None) -> OrderFill | None:
        position = await self.fetch_position(symbol)
        if position is None or position.contracts <= 0:
            return None
        close_qty = position.contracts if qty is None else min(qty, position.contracts)
        if close_qty <= 0:
            return None
        constraints = self.constraints[symbol]
        close_qty = self.amount_to_precision(
            symbol, floor_to_step(close_qty, constraints.amount_step)
        )
        close_side = "sell" if position.side.lower() == "long" else "buy"
        order = await self._create_order_safe(
            symbol=symbol,
            order_type="market",
            side=close_side,
            amount=close_qty,
            price=None,
            params={
                "reduceOnly": True,
                "clientOrderId": make_client_order_id("clx"),
            },
        )
        order_id = str(order.get("id") or "")
        final = await self._wait_order(order_id, symbol, timeout=15.0)
        return OrderFill(
            order_id=order_id,
            status=str(final.get("status") or ""),
            filled=_order_filled(final),
            average=_order_average(final),
            fee=_order_fee(final),
            raw=final,
            fee_kind=_order_fee_kind(final),
        )

    async def flatten_symbols(self, symbols: list[str]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for symbol in symbols:
            await self.cancel_bot_orders(symbol)
            try:
                fill = await self.market_close(symbol)
                result[symbol] = (
                    {"filled": fill.filled, "average": fill.average}
                    if fill is not None
                    else {"filled": 0.0}
                )
            except Exception as exc:
                result[symbol] = {"error": str(exc)}
                log_event(
                    self.alerts.logger,
                    "flatten_failed",
                    "could not flatten position",
                    level=40,
                    symbol=symbol,
                    error=str(exc),
                )
        return result

    # --------------------------------------------------------------- queries
    async def fetch_positions(self) -> list[PositionSnapshot]:
        """Fetch all positions once and filter locally.

        ccxt's Bybit adapter rejects ``fetch_positions([a, b, ...])`` with
        "does not accept an array with more than one symbol".  Calling without
        the symbols argument is valid for Bybit and avoids N per-symbol calls.
        """

        raw = await self._with_retries(
            lambda: self.exchange.fetch_positions(),
            "fetch_positions",
        )
        configured = set(self.settings.symbols)
        snapshots: list[PositionSnapshot] = []
        for position in raw or []:
            symbol = str(position.get("symbol") or "")
            if symbol not in configured:
                continue
            contracts = _safe_float(position.get("contracts"))
            if contracts <= 0:
                continue
            snapshots.append(
                PositionSnapshot(
                    symbol=symbol,
                    side=str(position.get("side") or ""),
                    contracts=contracts,
                    entry_price=_safe_float(position.get("entryPrice")),
                    mark_price=_safe_float(position.get("markPrice")),
                    unrealized_pnl=_safe_float(position.get("unrealizedPnl")),
                    leverage=_safe_float(position.get("leverage")) or None,
                )
            )
        return snapshots

    async def fetch_position(self, symbol: str) -> PositionSnapshot | None:
        positions = await self.fetch_positions()
        for position in positions:
            if position.symbol == symbol:
                return position
        return None

    async def fetch_open_orders(self, symbol: str) -> list[OrderSnapshot]:
        raw = await self._with_retries(
            lambda: self.exchange.fetch_open_orders(symbol), f"fetch_open_orders({symbol})"
        )
        return [_snapshot_order(order) for order in raw or []]

    async def fetch_open_orders_all(self) -> list[OrderSnapshot]:
        orders: list[OrderSnapshot] = []
        for symbol in self.settings.symbols:
            orders.extend(await self.fetch_open_orders(symbol))
        return orders

    async def fetch_order_safe(self, order_id: str, symbol: str) -> dict[str, Any] | None:
        if not order_id:
            return None
        try:
            return await self._with_retries(
                lambda: self.exchange.fetch_order(order_id, symbol),
                f"fetch_order({order_id})",
            )
        except Exception as exc:
            text = str(exc).lower()
            if "not found" in text or "does not exist" in text:
                return None
            raise

    async def fetch_order_fill(self, order_id: str, symbol: str) -> OrderFill | None:
        order = await self.fetch_order_safe(order_id, symbol)
        if order is None:
            return None
        return OrderFill(
            order_id=order_id,
            status=str(order.get("status") or "").lower(),
            filled=_order_filled(order),
            average=_order_average(order),
            fee=_order_fee(order),
            raw=order,
            fee_kind=_order_fee_kind(order),
        )

    async def fetch_snapshots_for_trade(
        self, order_ids: list[str], symbol: str
    ) -> list[OrderSnapshot]:
        snapshots: list[OrderSnapshot] = []
        for order_id in order_ids:
            try:
                order = await self.fetch_order_safe(order_id, symbol)
            except Exception:
                order = None
            if order:
                snapshots.append(_snapshot_order(order))
        return snapshots

    # ------------------------------------------------------------------ retry
    async def _with_retries(
        self,
        function: Callable[[], Awaitable[T]],
        label: str,
        *,
        attempts: int | None = None,
    ) -> T:
        total = attempts or self.settings.order_retry_attempts
        delay = self.settings.order_retry_base_seconds
        for attempt in range(1, total + 1):
            try:
                return await function()
            except Exception as exc:
                if not _is_retryable(exc) or attempt >= total:
                    raise
                log_event(
                    self.alerts.logger,
                    "retryable_exchange_error",
                    "retrying exchange call",
                    level=30,
                    call=label,
                    attempt=attempt,
                    attempts=total,
                    error=str(exc),
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, 10.0)
        raise RuntimeError("unreachable retry state")

    async def _create_order_safe(
        self,
        *,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Create an order without blind retries after ambiguous failures."""

        client_id = str(params.get("clientOrderId") or make_client_order_id("ord"))
        params = {**params, "clientOrderId": client_id}
        delay = self.settings.order_retry_base_seconds
        for attempt in range(1, self.settings.order_retry_attempts + 1):
            try:
                order = await self.exchange.create_order(
                    symbol, order_type, side, amount, price, params
                )
                return order
            except Exception as exc:
                if _is_rate_limit(exc) and attempt < self.settings.order_retry_attempts:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2.0, 10.0)
                    continue
                if "orderlinkid" in str(exc).lower() and (
                    "duplicate" in str(exc).lower() or "exists" in str(exc).lower()
                ):
                    recovered = await self._find_order_by_client_id(symbol, client_id)
                    if recovered is not None:
                        return recovered
                if _is_ambiguous_network_error(exc):
                    recovered = await self._find_order_by_client_id(symbol, client_id)
                    if recovered is not None:
                        log_event(
                            self.alerts.logger,
                            "order_recovered_after_timeout",
                            "recovered order state after ambiguous network error",
                            level=30,
                            symbol=symbol,
                            client_order_id=client_id,
                            order_id=recovered.get("id"),
                        )
                        return recovered
                    raise OrderStateUnknown(
                        f"create_order({symbol}) state unknown after {exc}"
                    ) from exc
                raise
        raise OrderStateUnknown(f"could not create order for {symbol}")

    async def _find_order_by_client_id(self, symbol: str, client_id: str) -> dict[str, Any] | None:
        """Best-effort lookup used only after an ambiguous create-order failure."""

        for fetcher_name in ("fetch_open_orders", "fetch_closed_orders"):
            fetcher = getattr(self.exchange, fetcher_name, None)
            if fetcher is None:
                continue
            try:
                orders = await fetcher(symbol)
            except Exception:
                continue
            for order in orders or []:
                if str(order.get("clientOrderId") or "") == client_id:
                    return order
        return None

    async def _wait_order(self, order_id: str, symbol: str, *, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            last = await self.fetch_order_safe(order_id, symbol)
            if last is not None:
                status = str(last.get("status") or "").lower()
                if status in ("closed", "filled", "canceled", "cancelled", "rejected", "expired"):
                    return last
            await asyncio.sleep(self.settings.order_poll_interval_seconds)
        if last is None:
            raise ExecutorError(f"order {order_id} could not be read")
        return last


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def _snapshot_order(order: dict[str, Any]) -> OrderSnapshot:
    info = order.get("info") or {}
    stop_price = (
        _safe_float(order.get("stopPrice"))
        or _safe_float(order.get("triggerPrice"))
        or _safe_float(info.get("triggerPrice"))
        or None
    )
    reduce_raw = (
        order.get("reduceOnly") if order.get("reduceOnly") is not None else info.get("reduceOnly")
    )
    reduce_only = (
        reduce_raw
        if isinstance(reduce_raw, bool)
        else str(reduce_raw).strip().lower() in ("true", "1", "yes")
    )
    return OrderSnapshot(
        id=str(order.get("id") or ""),
        symbol=str(order.get("symbol") or ""),
        side=str(order.get("side") or ""),
        type=str(order.get("type") or ""),
        amount=_safe_float(order.get("amount")),
        filled=_safe_float(order.get("filled")),
        remaining=_safe_float(order.get("remaining")),
        price=_safe_float(order.get("price")) or None,
        stop_price=stop_price,
        status=str(order.get("status") or ""),
        reduce_only=reduce_only,
        client_order_id=(str(order.get("clientOrderId")) if order.get("clientOrderId") else None),
    )


def _flatten_url_strings(value: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            strings.extend(_flatten_url_strings(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            strings.extend(_flatten_url_strings(item))
    return strings


def _extract_unified_equity(info: dict[str, Any]) -> float | None:
    result = info.get("result") or {}
    rows = result.get("list") or []
    for row in rows:
        for key in ("totalEquity", "equity", "totalWalletBalance"):
            value = _safe_float(row.get(key))
            if value > 0:
                return value
    return None


def _extract_unified_available(info: dict[str, Any]) -> float | None:
    result = info.get("result") or {}
    rows = result.get("list") or []
    for row in rows:
        for key in (
            "totalAvailableBalance",
            "availableToWithdraw",
            "availableBalance",
        ):
            value = _safe_float(row.get(key))
            if value > 0:
                return value
    return None


def _order_filled(order: dict[str, Any] | None) -> float:
    if not order:
        return 0.0
    filled = _safe_float(order.get("filled"))
    if filled <= 0:
        filled = _safe_float((order.get("info") or {}).get("cumExecQty"))
    return filled


def _order_average(order: dict[str, Any] | None) -> float | None:
    if not order:
        return None
    average = _safe_float(order.get("average"))
    if average <= 0:
        cost = _safe_float(order.get("cost"))
        filled = _order_filled(order)
        if cost > 0 and filled > 0:
            average = cost / filled
    return average if average > 0 else None


def _order_fee_kind(order: dict[str, Any] | None) -> str | None:
    if not order:
        return None
    info = order.get("info") or {}
    raw = str(order.get("takerOrMaker") or info.get("takerOrMaker") or "").lower()
    if raw in ("maker", "taker"):
        return raw
    return None


def _order_fee(order: dict[str, Any]) -> float:
    fee = order.get("fee") or {}
    if isinstance(fee, dict):
        cost = _safe_float(fee.get("cost"))
        if cost:
            return abs(cost)
    fees = order.get("fees") or []
    total = 0.0
    for item in fees:
        if isinstance(item, dict):
            total += abs(_safe_float(item.get("cost")))
    return total


def _position_index(position: dict[str, Any]) -> int | None:
    info = position.get("info") or {}
    raw = position.get("positionIdx")
    if raw is None and isinstance(info, dict):
        raw = info.get("positionIdx")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return numeric if math.isfinite(numeric) else 0.0


def _is_rate_limit(exc: Exception) -> bool:
    if ccxt_async is None:
        return False
    return isinstance(
        exc,
        (
            ccxt_async.RateLimitExceeded,
            ccxt_async.DDoSProtection,
        ),
    )


def _is_retryable(exc: Exception) -> bool:
    if ccxt_async is None:
        return False
    return isinstance(
        exc,
        (
            ccxt_async.RateLimitExceeded,
            ccxt_async.DDoSProtection,
            ccxt_async.ExchangeNotAvailable,
            ccxt_async.RequestTimeout,
            ccxt_async.NetworkError,
        ),
    )


def _is_ambiguous_network_error(exc: Exception) -> bool:
    if ccxt_async is None:
        return False
    return isinstance(
        exc,
        (
            ccxt_async.RequestTimeout,
            ccxt_async.NetworkError,
            ccxt_async.ExchangeNotAvailable,
        ),
    )


def _is_benign_exchange_message(message: str) -> bool:
    text = message.lower()
    return any(
        phrase in text
        for phrase in (
            "not modified",
            "no need",
            "already",
            "110025",
            "110026",
            "110027",
            "position mode is not modified",
            "margin has not been modified",
            "cross/isolated margin mode has not been modified",
        )
    )


def _requires_leverage_parameter(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        phrase in text
        for phrase in (
            "requires a leverage parameter",
            "leverage parameter",
            "leverage is required",
            "sell_leverage",
            "sellleverage",
        )
    )


def _is_transport_failure(exc: Exception) -> bool:
    if ccxt_async is None:
        return False
    return isinstance(
        exc,
        (
            ccxt_async.NetworkError,
            ccxt_async.ExchangeNotAvailable,
            ccxt_async.RequestTimeout,
            ccxt_async.RateLimitExceeded,
            ccxt_async.DDoSProtection,
        ),
    )


def _is_margin_related_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        phrase in text
        for phrase in (
            "margin",
            "isolate",
            "portfolio",
            "position mode",
            "account mode",
            "risk limit",
            "trade mode",
        )
    )


def _is_margin_mode_unchanged(exc: Exception) -> bool:
    text = str(exc).lower()
    if _exception_code(exc) in {"110025", "110026", "110027"}:
        return True
    return any(
        phrase in text
        for phrase in (
            "margin mode has not been modified",
            "cross/isolated margin mode has not been modified",
            "no need to change margin",
        )
    )


def _is_uta_margin_mode_error(exc: Exception) -> bool:
    """Recognize Bybit UTA/portfolio rejections of account margin changes."""

    text = str(exc).lower()
    code = _exception_code(exc)
    if code in {"100028", "110015", "110038"}:
        return True
    return any(
        phrase in text
        for phrase in (
            "unified account",
            "unified trading account",
            "portfolio margin",
            "position is in cross margin mode",
            "already in cross margin mode",
            "margin mode is not supported",
            "cannot be accessed by unified account",
            "not allowed to change leverage due to portfolio",
        )
    )


def _exception_code(exc: Exception) -> str | None:
    info = getattr(exc, "info", None)
    if isinstance(info, dict):
        for key in ("retCode", "ret_code", "code"):
            value = info.get(key)
            if value is not None:
                return str(value)
    text = str(exc)
    for token in ("ErrCode:", "retCode:", "code:"):
        if token.lower() in text.lower():
            start = text.lower().find(token.lower()) + len(token)
            digits = ""
            for character in text[start:].lstrip(" '\"="):
                if character.isdigit():
                    digits += character
                elif digits:
                    break
            if digits:
                return digits
    return None


def make_client_order_id(prefix: str) -> str:
    """Create a Bybit-safe client order id (<= 36 chars, deterministic prefix)."""

    suffix = uuid.uuid4().hex[:24]
    value = f"{BOT_CLIENT_ORDER_PREFIX}{prefix}-{suffix}"
    return value[:36]
