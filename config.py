"""Typed configuration for the Resistance Sweep & Candle Suppression bot.

All settings can be supplied through environment variables or a local ``.env``
file.  The module intentionally has no import-time side effects: importing
``config`` never creates clients, reads credentials into logs, or starts a bot.

Safety model
------------
* ``TRADING_MODE=live`` requires ``CONFIRM_LIVE_TRADING=true``.  The setting is
  validated at construction time, so a live configuration cannot even be
  instantiated without the explicit flag.
* ``demo`` and ``live`` require API credentials.  The Bybit *demo trading*
  environment uses a separate set of API keys from the live account.
* The default mode is ``backtest``.  Running ``python main.py`` without a
  complete demo/live configuration will fail safely instead of trading.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SYMBOLS = ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT")

TradingMode = Literal["demo", "live", "backtest"]
ConfirmationMode = Literal["volume_bearish", "break_low", "either"]
LongConfirmationMode = Literal["volume_bullish", "break_high", "either"]
OrphanPolicy = Literal["flatten", "halt"]


def _split_csv(value: str) -> list[str]:
    """Parse a comma-separated environment list while tolerating a JSON list."""

    text = value.strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("SYMBOLS JSON value must be a list")
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [item.strip() for item in text.split(",") if item.strip()]


class Settings(BaseSettings):
    """Complete runtime configuration.

    Field names map case-insensitively to environment variables, e.g.
    ``risk_per_trade`` -> ``RISK_PER_TRADE``.  Lists accept either a JSON array
    or a comma-separated string.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
    )

    # ------------------------------------------------------------------ mode
    trading_mode: TradingMode = "backtest"
    confirm_live_trading: bool = False
    demo_fallback_to_testnet: bool = True
    exchange_id: Literal["bybit"] = "bybit"
    api_key: SecretStr | None = None
    api_secret: SecretStr | None = None
    recv_window_ms: int = Field(default=10_000, ge=1_000, le=60_000)

    # -------------------------------------------------------------- universe
    symbols: Annotated[list[str], NoDecode] = Field(default_factory=lambda: list(DEFAULT_SYMBOLS))

    # ------------------------------------------------------ strategy / signal
    entry_timeframe: Literal["15m"] = "15m"
    htf_timeframe: Literal["1h"] = "1h"
    htf_ema_period: int = Field(default=200, ge=20, le=1_000)
    swing_lookback: int = Field(default=24, ge=5, le=200)
    pivot_left: int = Field(default=3, ge=1, le=10)
    pivot_right: int = Field(default=3, ge=1, le=10)
    atr_period: int = Field(default=14, ge=2, le=100)
    volume_sma_period: int = Field(default=20, ge=2, le=200)
    sweep_proximity_atr: float = Field(default=0.15, ge=0.0, le=2.0)
    upper_wick_body_mult: float = Field(default=2.0, ge=1.0, le=20.0)
    close_position_max: float = Field(default=0.35, gt=0.0, le=1.0)
    confirmation_mode: ConfirmationMode = "volume_bearish"
    lower_wick_body_mult: float = Field(default=2.0, ge=1.0, le=20.0)
    close_position_min: float = Field(default=0.65, ge=0.0, lt=1.0)
    close_position_tolerance: float = Field(default=0.002, ge=0.0, lt=0.1)
    long_confirmation_mode: LongConfirmationMode = "break_high"
    sweep_volume_mult: float = Field(default=1.3, ge=1.0, le=10.0)
    break_low_volume_mult: float = Field(default=1.0, ge=1.0, le=10.0)
    break_high_volume_mult: float = Field(default=1.0, ge=1.0, le=10.0)
    stop_atr_buffer: float = Field(default=0.5, ge=0.0, le=5.0)
    enable_short_strategy: bool = True
    enable_long_strategy: bool = True
    # Extra guard against chasing a signal that was generated long ago (restart).
    max_signal_age_seconds: int = Field(default=120, ge=0, le=3_600)

    # ---------------------------------------------------------- order routing
    entry_limit_offset_pct: float = Field(default=0.0003, ge=0.0, le=0.01)
    post_only_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    order_poll_interval_seconds: float = Field(default=2.0, gt=0.0, le=30.0)
    max_slippage_pct: float = Field(default=0.001, ge=0.0, le=0.05)
    order_retry_attempts: int = Field(default=4, ge=1, le=10)
    order_retry_base_seconds: float = Field(default=0.75, gt=0.0, le=10.0)
    trigger_by: Literal["LastPrice", "MarkPrice", "IndexPrice"] = "LastPrice"

    # ------------------------------------------------------------------ risk
    risk_per_trade: float = Field(default=0.01, gt=0.0, le=0.1)
    max_leverage: int = Field(default=3, ge=1, le=3)
    max_concurrent_positions: int = Field(
        default=2,
        ge=1,
        le=10,
        validation_alias=AliasChoices("MAX_CONCURRENT_POSITIONS", "MAX_CONCURRENT_SHORTS"),
    )
    tp1_r_multiple: float = Field(default=1.5, gt=0.0, le=20.0)
    tp2_r_multiple: float = Field(default=2.8, gt=0.0, le=50.0)
    tp1_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    breakeven_fee_buffer_pct: float = Field(default=0.0015, ge=0.0, le=0.02)

    daily_drawdown_limit: float = Field(default=0.15, gt=0.0, le=0.5)
    daily_drawdown_window_hours: int = Field(default=24, ge=1, le=168)
    daily_drawdown_halt_hours: int = Field(default=24, ge=1, le=168)
    daily_drawdown_close_positions: bool = True
    max_consecutive_losses: int = Field(default=3, ge=1, le=20)
    loss_cooldown_hours: int = Field(default=6, ge=1, le=168)

    # --------------------------------------------------------------- runtime
    monitor_interval_seconds: float = Field(default=5.0, ge=1.0, le=60.0)
    equity_sample_seconds: int = Field(default=60, ge=5, le=3_600)
    candle_close_delay_seconds: float = Field(default=2.0, ge=0.0, le=60.0)
    ohlcv_limit_15m: int = Field(default=500, ge=100, le=1_000)
    ohlcv_limit_1h: int = Field(default=600, ge=220, le=1_000)
    close_positions_on_shutdown: bool = False
    reconcile_orphan_policy: OrphanPolicy = "flatten"
    state_file: Path = Path("state/bot_state.json")
    log_file: Path = Path("logs/bot.jsonl")
    results_dir: Path = Path("results")
    report_dir: Path = Path("reports")
    dashboard_enabled: bool = False
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = Field(default=8080, ge=1, le=65_535)
    dashboard_stale_seconds: int = Field(default=90, ge=5, le=3_600)
    dashboard_stopped_seconds: int = Field(default=300, ge=30, le=86_400)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # -------------------------------------------------------------- alerts
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    discord_webhook_url: SecretStr | None = None
    alert_timeout_seconds: float = Field(default=8.0, gt=0.0, le=60.0)

    # ------------------------------------------------------------ backtest
    backtest_initial_equity: float = Field(default=1_000.0, gt=0.0)
    backtest_maker_fee: float = Field(default=0.0002, ge=0.0, le=0.01)
    backtest_taker_fee: float = Field(default=0.00055, ge=0.0, le=0.01)
    backtest_slippage_pct: float = Field(default=0.0002, ge=0.0, le=0.02)
    backtest_default_amount_step: float = Field(default=0.001, gt=0.0)
    backtest_default_price_step: float = Field(default=0.01, gt=0.0)
    backtest_default_min_amount: float = Field(default=0.001, ge=0.0)
    backtest_default_min_notional: float = Field(default=5.0, ge=0.0)
    backtest_days_per_year: int = Field(default=365, ge=1, le=366)

    # ------------------------------------------------------------ validation
    @field_validator("symbols", mode="before")
    @classmethod
    def _parse_symbols(cls, value: object) -> object:
        if isinstance(value, str):
            parsed = _split_csv(value)
            if not parsed:
                raise ValueError("SYMBOLS must contain at least one market")
            return parsed
        if isinstance(value, (list, tuple, set)):
            values = [str(item).strip() for item in value if str(item).strip()]
            if not values:
                raise ValueError("SYMBOLS must contain at least one market")
            return values
        return value

    @field_validator("symbols")
    @classmethod
    def _validate_symbols(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for symbol in value:
            if "/" not in symbol or ":" not in symbol:
                raise ValueError(
                    f"Unsupported symbol {symbol!r}; use ccxt linear-swap notation "
                    "such as BTC/USDT:USDT"
                )
            if symbol not in normalized:
                normalized.append(symbol)
        if len(normalized) > 20:
            raise ValueError("At most 20 symbols are supported")
        return normalized

    @field_validator("api_key", "api_secret", "telegram_bot_token", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("telegram_chat_id", mode="before")
    @classmethod
    def _empty_string_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("discord_webhook_url", mode="before")
    @classmethod
    def _validate_webhook(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, str) and not value.startswith(
            ("https://discord.com/api/webhooks/", "https://discordapp.com/api/webhooks/")
        ):
            raise ValueError("DISCORD_WEBHOOK_URL must be a Discord webhook URL")
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> Settings:
        if not self.enable_short_strategy and not self.enable_long_strategy:
            raise ValueError(
                "At least one of ENABLE_SHORT_STRATEGY / ENABLE_LONG_STRATEGY must be true"
            )
        if self.tp1_r_multiple >= self.tp2_r_multiple:
            raise ValueError("TP1 R-multiple must be lower than TP2 R-multiple")
        if self.tp1_fraction != 0.5:
            # The strategy description explicitly fixes a 50/50 split.  Keeping
            # this validated prevents surprising risk changes through env vars.
            raise ValueError("TP1 fraction must be 0.5 for this strategy")
        if self.entry_limit_offset_pct > self.max_slippage_pct:
            raise ValueError("ENTRY_LIMIT_OFFSET_PCT should not exceed MAX_SLIPPAGE_PCT")
        if self.trading_mode == "live" and not self.confirm_live_trading:
            raise ValueError(
                "Refusing live configuration: set CONFIRM_LIVE_TRADING=true "
                "explicitly before running in live mode"
            )
        if self.trading_mode in ("demo", "live") and not (self.api_key and self.api_secret):
            raise ValueError(
                f"{self.trading_mode} mode requires API_KEY and API_SECRET "
                "(use keys created inside Bybit Demo Trading for demo mode)"
            )
        # CONFIRM_LIVE_TRADING may remain set while running a backtest; it acts
        # as authorization only when TRADING_MODE is actually "live".
        return self

    # ---------------------------------------------------------- convenience
    @computed_field  # type: ignore[prop-decorator]
    @property
    def entry_timeframe_minutes(self) -> int:
        return 15

    @computed_field  # type: ignore[prop-decorator]
    @property
    def htf_timeframe_minutes(self) -> int:
        return 60

    def resolved_state_file(self) -> Path:
        return _resolve_path(self.state_file)

    def resolved_log_file(self) -> Path:
        return _resolve_path(self.log_file)

    def resolved_results_dir(self) -> Path:
        return _resolve_path(self.results_dir)

    def resolved_report_dir(self) -> Path:
        return _resolve_path(self.report_dir)

    def strategy_params(self) -> dict[str, object]:
        """Return a settings slice consumable by ``strategy.StrategyParams``."""

        return {
            "timeframe": self.entry_timeframe,
            "htf": self.htf_timeframe,
            "htf_ema_period": self.htf_ema_period,
            "swing_lookback": self.swing_lookback,
            "pivot_left": self.pivot_left,
            "pivot_right": self.pivot_right,
            "atr_period": self.atr_period,
            "volume_sma_period": self.volume_sma_period,
            "sweep_proximity_atr": self.sweep_proximity_atr,
            "upper_wick_body_mult": self.upper_wick_body_mult,
            "close_position_max": self.close_position_max,
            "confirmation_mode": self.confirmation_mode,
            "lower_wick_body_mult": self.lower_wick_body_mult,
            "close_position_min": self.close_position_min,
            "close_position_tolerance": self.close_position_tolerance,
            "long_confirmation_mode": self.long_confirmation_mode,
            "sweep_volume_mult": self.sweep_volume_mult,
            "break_low_volume_mult": self.break_low_volume_mult,
            "break_high_volume_mult": self.break_high_volume_mult,
            "stop_atr_buffer": self.stop_atr_buffer,
            "tp1_r_multiple": self.tp1_r_multiple,
            "tp2_r_multiple": self.tp2_r_multiple,
        }

    def safe_summary(self) -> dict[str, object]:
        """Non-secret summary suitable for startup logs and ``--check``."""

        return {
            "trading_mode": self.trading_mode,
            "confirm_live_trading": self.confirm_live_trading,
            "exchange_id": self.exchange_id,
            "api_key_configured": bool(self.api_key),
            "api_secret_configured": bool(self.api_secret),
            "symbols": self.symbols,
            "entry_timeframe": self.entry_timeframe,
            "htf_timeframe": self.htf_timeframe,
            "risk_per_trade": self.risk_per_trade,
            "max_leverage": self.max_leverage,
            "max_concurrent_positions": self.max_concurrent_positions,
            "enable_short_strategy": self.enable_short_strategy,
            "enable_long_strategy": self.enable_long_strategy,
            "daily_drawdown_limit": self.daily_drawdown_limit,
            "max_consecutive_losses": self.max_consecutive_losses,
            "state_file": str(self.resolved_state_file()),
            "report_dir": str(self.resolved_report_dir()),
            "dashboard_enabled": self.dashboard_enabled,
            "dashboard_url": (
                f"http://{self.dashboard_host}:{self.dashboard_port}"
                if self.dashboard_enabled
                else None
            ),
            "telegram_configured": bool(self.telegram_bot_token and self.telegram_chat_id),
            "discord_configured": bool(self.discord_webhook_url),
        }


def _resolve_path(path: Path) -> Path:
    """Resolve relative paths against the project root, not the shell CWD."""

    return path if path.is_absolute() else (PROJECT_ROOT / path)


def decimal_from_float(value: float) -> Decimal:
    """Stable Decimal conversion for exchange precision rounding."""

    return Decimal(str(value))


def load_settings(**overrides: object) -> Settings:
    """Load settings with optional test/CLI overrides."""

    return Settings(**overrides)
