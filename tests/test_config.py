from __future__ import annotations

import pytest
from pydantic import ValidationError

from config import Settings


def test_default_backtest_config() -> None:
    settings = Settings(_env_file=None)
    assert settings.trading_mode == "backtest"
    assert settings.symbols == [
        "BTC/USDT:USDT",
        "ETH/USDT:USDT",
        "SOL/USDT:USDT",
    ]
    assert settings.risk_per_trade == 0.01
    assert settings.max_leverage == 3
    assert settings.daily_drawdown_limit == 0.15
    assert settings.confirmation_mode == "volume_bearish"


def test_daily_drawdown_limit_allows_at_least_25_percent() -> None:
    settings = Settings(
        trading_mode="backtest",
        daily_drawdown_limit=0.25,
        _env_file=None,
    )
    assert settings.daily_drawdown_limit == 0.25


def test_live_requires_explicit_confirmation() -> None:
    with pytest.raises(ValidationError):
        Settings(
            trading_mode="live",
            api_key="k",
            api_secret="s",
            _env_file=None,
        )
    settings = Settings(
        trading_mode="live",
        confirm_live_trading=True,
        api_key="k",
        api_secret="s",
        _env_file=None,
    )
    assert settings.trading_mode == "live"


def test_demo_requires_keys() -> None:
    with pytest.raises(ValidationError):
        Settings(trading_mode="demo", _env_file=None)
    settings = Settings(
        trading_mode="demo",
        api_key="k",
        api_secret="s",
        _env_file=None,
    )
    assert settings.trading_mode == "demo"


def test_symbols_accept_comma_separated() -> None:
    settings = Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT, ETH/USDT:USDT",
        _env_file=None,
    )
    assert settings.symbols == ["BTC/USDT:USDT", "ETH/USDT:USDT"]


def test_symbols_reject_spot_notation() -> None:
    with pytest.raises(ValidationError):
        Settings(trading_mode="backtest", symbols="BTC/USDT", _env_file=None)


def test_tp_order_must_be_increasing() -> None:
    with pytest.raises(ValidationError):
        Settings(
            trading_mode="backtest",
            tp1_r_multiple=3.0,
            tp2_r_multiple=2.0,
            _env_file=None,
        )


def test_safe_summary_hides_secrets() -> None:
    settings = Settings(
        trading_mode="demo",
        api_key="super-secret-key",
        api_secret="super-secret-value",
        _env_file=None,
    )
    summary = settings.safe_summary()
    serialized = str(summary)
    assert "super-secret" not in serialized
    assert summary["api_key_configured"] is True
