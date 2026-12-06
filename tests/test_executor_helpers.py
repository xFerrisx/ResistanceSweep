from __future__ import annotations

import logging
from types import SimpleNamespace

import ccxt.async_support as ccxt_async
import pytest

from config import Settings
from executor import (
    BybitExecutor,
    EntryFill,
    _flatten_url_strings,
    _snapshot_order,
    make_client_order_id,
)
from risk_manager import MarketConstraints
from state_store import BOT_CLIENT_ORDER_PREFIX


class FakeAlerts:
    logger = logging.getLogger("executor-test")

    async def notify(self, *args, **kwargs):
        return None


class FakeMarginExchange:
    def __init__(
        self,
        *,
        unified: bool,
        margin_error: Exception | None = None,
    ):
        self.unified = unified
        self.margin_error = margin_error
        self.margin_calls: list[tuple[str, str | None, dict]] = []
        self.leverage_calls: list[tuple[int, str]] = []

    async def is_unified_enabled(self):
        return [False, self.unified]

    async def set_margin_mode(self, marginMode, symbol=None, params=None):
        self.margin_calls.append((marginMode, symbol, params or {}))
        if self.margin_error is not None:
            raise self.margin_error
        return {}

    async def set_leverage(self, leverage, symbol):
        self.leverage_calls.append((leverage, symbol))
        return {}

    async def fetch_position_mode(self, symbol):
        return {"hedged": False}


class FakePositionsExchange:
    def __init__(self, positions):
        self.positions = positions
        self.calls: list[tuple[tuple, dict]] = []

    async def fetch_positions(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.positions


class FakePositionModeExchange(FakeMarginExchange):
    def __init__(self, *, positions=None, unified: bool = True):
        super().__init__(unified=unified)
        self.positions = positions or []
        self.position_calls: list[tuple[tuple, dict]] = []
        self.position_mode_calls: list[tuple[bool, str]] = []

    async def fetch_position_mode(self, symbol):
        raise ccxt_async.NotSupported("bybit fetchPositionMode() is not supported yet")

    async def fetch_positions(self, *args, **kwargs):
        self.position_calls.append((args, kwargs))
        return self.positions

    async def set_position_mode(self, hedged, symbol=None, params=None):
        self.position_mode_calls.append((hedged, symbol))
        return {}


@pytest.mark.asyncio
async def test_long_stop_and_take_profit_use_sell_orders(monkeypatch) -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT",
        max_leverage=3,
        _env_file=None,
    )
    executor = BybitExecutor(settings, FakeAlerts())
    executor.constraints["BTC/USDT:USDT"] = MarketConstraints(
        "BTC/USDT:USDT", 0.001, 0.1, min_amount=0.001, min_notional=5.0
    )
    executor.exchange = SimpleNamespace(
        amount_to_precision=lambda symbol, value: round(value, 3),
        price_to_precision=lambda symbol, value: round(value, 1),
    )
    calls: list[dict] = []

    async def fake_create_order(**kwargs):
        calls.append(kwargs)
        return {"id": f"o-{len(calls)}"}

    monkeypatch.setattr(executor, "_create_order_safe", fake_create_order)
    assert executor.normalize_stop("BTC/USDT:USDT", 99.04, "long") == pytest.approx(99.0)

    await executor.place_stop_loss(symbol="BTC/USDT:USDT", qty=1.0, stop_price=99.0, side="long")
    await executor.place_take_profit(symbol="BTC/USDT:USDT", qty=2.0, price=103.0, side="long")
    assert calls[0]["side"] == "sell"
    assert calls[0]["params"]["stopLossPrice"] == pytest.approx(99.0)
    assert calls[1]["side"] == "sell"
    assert calls[1]["price"] == pytest.approx(103.0)


@pytest.mark.asyncio
async def test_long_post_only_entry_waits_for_rally_and_buys(monkeypatch) -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT",
        max_leverage=3,
        post_only_timeout_seconds=2,
        _env_file=None,
    )
    executor = BybitExecutor(settings, FakeAlerts())
    executor.constraints["BTC/USDT:USDT"] = MarketConstraints(
        "BTC/USDT:USDT", 0.001, 0.1, min_amount=0.001, min_notional=5.0
    )
    executor.exchange = SimpleNamespace(
        amount_to_precision=lambda symbol, value: round(value, 3),
        price_to_precision=lambda symbol, value: round(value, 1),
    )
    calls: list[dict] = []

    async def fake_ticker(symbol):
        return 100.6

    async def fake_create_order(**kwargs):
        calls.append(kwargs)
        return {"id": "long-entry"}

    async def fake_await(order_id, symbol, qty, limit, **kwargs):
        return EntryFill(
            filled_qty=qty,
            average_price=limit,
            order_ids=[order_id],
            client_order_id="c",
        )

    monkeypatch.setattr(executor, "fetch_ticker_price", fake_ticker)
    monkeypatch.setattr(executor, "_create_order_safe", fake_create_order)
    monkeypatch.setattr(executor, "_await_entry_fill", fake_await)

    fill = await executor.create_post_only_entry(
        symbol="BTC/USDT:USDT",
        qty=1.0,
        intended_price=100.4,
        limit_price=100.5,
        side="long",
    )
    assert calls[0]["side"] == "buy"
    assert calls[0]["params"]["postOnly"] is True
    assert fill.filled_qty == pytest.approx(1.0)


def test_client_order_id_is_bybit_safe() -> None:
    first = make_client_order_id("ent")
    second = make_client_order_id("ent")
    assert first.startswith(BOT_CLIENT_ORDER_PREFIX)
    assert len(first) <= 36
    assert first != second


def test_order_snapshot_normalizes_string_booleans_and_trigger() -> None:
    snapshot = _snapshot_order(
        {
            "id": "abc",
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "type": "stop",
            "amount": "1.0",
            "filled": "0.0",
            "remaining": "1.0",
            "price": None,
            "reduceOnly": "true",
            "status": "open",
            "clientOrderId": "rsb-sl-1",
            "info": {"triggerPrice": "101.5"},
        }
    )
    assert snapshot.reduce_only is True
    assert snapshot.stop_price == 101.5
    assert snapshot.is_stop
    assert snapshot.is_open


def test_active_endpoint_detection_ignores_dormant_test_urls() -> None:
    executor = object.__new__(BybitExecutor)
    executor.exchange = SimpleNamespace(
        urls={
            "api": {"futures": "https://api.bybit.com"},
            "test": {"futures": "https://api-testnet.bybit.com"},
            "demotrading": {"futures": "https://api-demo.bybit.com"},
        }
    )
    assert not executor._is_demo_endpoint()
    assert not executor._is_testnet_endpoint()
    assert executor._api_endpoint_summary() == "https://api.bybit.com"

    executor.exchange.urls["api"] = {"futures": "https://api-demo.bybit.com"}
    assert executor._is_demo_endpoint()


def test_flatten_urls() -> None:
    urls = {"a": ["https://one", {"b": "https://two"}]}
    assert set(_flatten_url_strings(urls)) == {"https://one", "https://two"}


@pytest.mark.asyncio
async def test_prepare_symbols_passes_lowercase_isolated_and_leverage() -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT,ETH/USDT:USDT",
        max_leverage=3,
        _env_file=None,
    )
    exchange = FakeMarginExchange(unified=False)
    executor = BybitExecutor(settings, FakeAlerts())
    executor.exchange = exchange

    await executor.prepare_symbols()

    assert [call[0] for call in exchange.margin_calls] == ["isolated", "isolated"]
    assert [call[1] for call in exchange.margin_calls] == [
        "BTC/USDT:USDT",
        "ETH/USDT:USDT",
    ]
    assert all(call[2].get("leverage") == "3" for call in exchange.margin_calls)
    assert exchange.leverage_calls == [
        (3, "BTC/USDT:USDT"),
        (3, "ETH/USDT:USDT"),
    ]
    assert executor.isolated_margin_enforced is True


@pytest.mark.asyncio
async def test_uta_margin_rejection_warns_without_crashing() -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT,ETH/USDT:USDT",
        max_leverage=3,
        _env_file=None,
    )
    exchange = FakeMarginExchange(
        unified=True,
        margin_error=RuntimeError("unified account is forbidden (ErrCode: 100028)"),
    )
    executor = BybitExecutor(settings, FakeAlerts())
    executor.exchange = exchange

    await executor.prepare_symbols()

    # One account-level attempt is made, then the warning suppresses repeats.
    assert len(exchange.margin_calls) == 1
    assert exchange.margin_calls[0][0] == "isolated"
    assert exchange.margin_calls[0][2] == {}
    assert executor.unified_account is True
    assert executor.isolated_margin_enforced is False
    assert "UTA rejected isolated margin mode" in (executor.margin_mode_warning or "")
    assert len(exchange.leverage_calls) == 2


@pytest.mark.asyncio
async def test_uta_already_unchanged_margin_is_benign() -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT",
        max_leverage=3,
        _env_file=None,
    )
    exchange = FakeMarginExchange(
        unified=True,
        margin_error=RuntimeError(
            "Cross/isolated margin mode has not been modified. (ErrCode: 110026)"
        ),
    )
    executor = BybitExecutor(settings, FakeAlerts())
    executor.exchange = exchange

    await executor.prepare_symbols()

    assert executor.isolated_margin_enforced is True
    assert executor.margin_mode_warning is None
    assert len(exchange.leverage_calls) == 1


@pytest.mark.asyncio
async def test_fetch_position_mode_not_supported_with_no_positions_is_info_only(
    caplog,
) -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT,ETH/USDT:USDT",
        max_leverage=3,
        _env_file=None,
    )
    exchange = FakePositionModeExchange(positions=[])
    executor = BybitExecutor(settings, FakeAlerts())
    executor.exchange = exchange

    with caplog.at_level(logging.INFO, logger="executor-test"):
        await executor.prepare_symbols()

    assert executor.position_mode_api_unsupported is True
    assert executor.position_mode_verified is None
    assert executor._position_mode_checked is True
    assert executor._position_mode_no_positions_logged is True
    # The fallback fetches all positions once, not once per configured symbol.
    assert len(exchange.position_calls) == 1
    events = [getattr(record, "event", "") for record in caplog.records]
    assert "position_mode_api_unsupported" in events
    assert "position_mode_check_failed" not in events


@pytest.mark.asyncio
async def test_fetch_position_mode_not_supported_verifies_one_way_from_position_idx() -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT",
        max_leverage=3,
        _env_file=None,
    )
    exchange = FakePositionModeExchange(
        positions=[
            {
                "symbol": "BTC/USDT:USDT",
                "contracts": 0.01,
                "positionIdx": 0,
                "info": {"positionIdx": 0},
            }
        ]
    )
    executor = BybitExecutor(settings, FakeAlerts())
    executor.exchange = exchange

    await executor.prepare_symbols()

    assert executor.position_mode_api_unsupported is True
    assert executor.position_mode_verified is True
    assert exchange.position_mode_calls == []


@pytest.mark.asyncio
async def test_fetch_position_mode_not_supported_switches_hedge_position() -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT",
        max_leverage=3,
        _env_file=None,
    )
    exchange = FakePositionModeExchange(
        positions=[
            {
                "symbol": "BTC/USDT:USDT",
                "contracts": 0.01,
                "positionIdx": 2,
                "info": {"positionIdx": 2},
            }
        ]
    )
    executor = BybitExecutor(settings, FakeAlerts())
    executor.exchange = exchange

    await executor.prepare_symbols()

    assert executor.position_mode_verified is True
    assert exchange.position_mode_calls == [(False, "BTC/USDT:USDT")]


@pytest.mark.asyncio
async def test_fetch_positions_does_not_pass_multi_symbol_array() -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT",
        _env_file=None,
    )
    exchange = FakePositionsExchange(
        [
            {
                "symbol": "BTC/USDT:USDT",
                "side": "short",
                "contracts": 0.01,
                "entryPrice": 100.0,
                "markPrice": 99.0,
                "unrealizedPnl": 1.0,
                "leverage": 3,
            },
            {
                "symbol": "ETH/USDT:USDT",
                "side": "short",
                "contracts": 0.0,
                "entryPrice": 0.0,
            },
            {
                "symbol": "SOL/USDT:USDT",
                "side": "short",
                "contracts": 2.0,
                "entryPrice": 150.0,
                "markPrice": 149.0,
                "unrealizedPnl": 2.0,
                "leverage": 3,
            },
            {
                "symbol": "XRP/USDT:USDT",
                "side": "short",
                "contracts": 10.0,
                "entryPrice": 2.0,
            },
        ]
    )
    executor = BybitExecutor(settings, FakeAlerts())
    executor.exchange = exchange

    positions = await executor.fetch_positions()

    assert exchange.calls == [((), {})]
    assert [position.symbol for position in positions] == [
        "BTC/USDT:USDT",
        "SOL/USDT:USDT",
    ]
    assert all(position.contracts > 0 for position in positions)
