"""Structured JSON logging and optional Telegram/Discord notifications.

Trading events are always emitted as one-line JSON to both the console and a
rotating log file.  External alerts are best-effort: a webhook outage must never
block order management or prevent a protective stop from being placed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import logging.handlers
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from config import Settings

Severity = Literal["debug", "info", "warning", "error", "critical"]

LOGGER_NAME = "resistance_sweep_bot"


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log line with structured extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", "log"),
            "message": record.getMessage(),
        }
        data = getattr(record, "data", None)
        if isinstance(data, dict):
            payload.update(data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False, separators=(",", ":"))


def configure_logging(log_file: str | Path, level: str = "INFO") -> logging.Logger:
    """Configure the dedicated bot logger without touching the root logger."""

    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # Avoid duplicate handlers when the runtime is constructed more than once
    # inside a test process.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = JsonFormatter()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    file_handler = logging.handlers.RotatingFileHandler(
        path,
        maxBytes=20 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    message: str,
    *,
    level: int = logging.INFO,
    **data: Any,
) -> None:
    logger.log(level, message, extra={"event": event, "data": data})


class AlertManager:
    """JSON logging plus optional async Telegram and Discord delivery."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.log_file = settings.resolved_log_file()
        self.logger = configure_logging(self.log_file, settings.log_level)
        self._session: Any | None = None
        self._delivery_tasks: set[asyncio.Task[None]] = set()
        self.enabled = bool(
            (settings.telegram_bot_token and settings.telegram_chat_id)
            or settings.discord_webhook_url
        )

    async def start(self) -> None:
        if not self.enabled:
            return
        try:
            import aiohttp

            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.settings.alert_timeout_seconds)
            )
        except Exception as exc:  # pragma: no cover - optional dependency failure
            self.enabled = False
            self.logger.exception(
                "could not initialize alert HTTP session",
                extra={"event": "alerts_init_failed", "data": {"error": str(exc)}},
            )

    async def close(self) -> None:
        if self._delivery_tasks:
            await asyncio.gather(*self._delivery_tasks, return_exceptions=True)
            self._delivery_tasks.clear()
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def notify(
        self,
        event: str,
        message: str,
        *,
        severity: Severity = "info",
        **data: Any,
    ) -> None:
        """Log immediately and deliver external alerts in the background.

        Order management must not wait on Telegram or Discord, so network
        delivery is scheduled as a task and exceptions are logged there.
        """

        level = getattr(logging, severity.upper(), logging.INFO)
        log_event(self.logger, event, message, level=level, **data)
        if not self.enabled or self._session is None:
            return

        text = _format_external_text(event, message, severity, data)
        task = asyncio.create_task(self._deliver(text))
        self._delivery_tasks.add(task)
        task.add_done_callback(self._delivery_tasks.discard)

    async def _deliver(self, text: str) -> None:
        tasks = []
        if self.settings.telegram_bot_token and self.settings.telegram_chat_id:
            tasks.append(self._send_telegram(text))
        if self.settings.discord_webhook_url:
            tasks.append(self._send_discord(text))
        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                log_event(
                    self.logger,
                    "alert_delivery_failed",
                    "external alert delivery failed",
                    level=logging.WARNING,
                    error=str(result),
                )

    async def _send_telegram(self, text: str) -> None:
        assert self.settings.telegram_bot_token is not None
        token = self.settings.telegram_bot_token.get_secret_value()
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": self.settings.telegram_chat_id,
            "text": text[:4_000],
            "disable_web_page_preview": True,
        }
        try:
            async with self._session.post(url, json=payload) as response:
                if response.status >= 400:
                    body = await response.text()
                    raise RuntimeError(f"Telegram HTTP {response.status}: {body[:300]}")
        except RuntimeError:
            raise
        except Exception as exc:
            # Never allow the bot token embedded in the request URL to reach logs.
            raise RuntimeError(f"Telegram request failed: {type(exc).__name__}") from None

    async def _send_discord(self, text: str) -> None:
        assert self.settings.discord_webhook_url is not None
        url = self.settings.discord_webhook_url.get_secret_value()
        payload = {"content": text[:1_900]}
        try:
            async with self._session.post(url, json=payload) as response:
                if response.status >= 400:
                    body = await response.text()
                    raise RuntimeError(f"Discord HTTP {response.status}: {body[:300]}")
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Discord request failed: {type(exc).__name__}") from None

    # Convenience wrappers for the most important operational events.
    async def entry(self, **data: Any) -> None:
        side = str(data.get("side") or "short").upper()
        await self.notify("entry", f"{side} entry opened", **data)

    async def tp1(self, **data: Any) -> None:
        await self.notify("tp1", "TP1 filled; stop moved to breakeven", **data)

    async def tp2(self, **data: Any) -> None:
        await self.notify("tp2", "TP2 filled; trade complete", **data)

    async def stop_out(self, **data: Any) -> None:
        await self.notify("stop_out", "position stopped out", severity="warning", **data)

    async def kill_switch(self, **data: Any) -> None:
        await self.notify("kill_switch", "risk kill-switch triggered", severity="critical", **data)

    async def error(self, message: str, **data: Any) -> None:
        await self.notify("error", message, severity="error", **data)

    async def report(self, digest: str, **data: Any) -> None:
        await self.notify("report", digest, severity="info", **data)


def _format_external_text(event: str, message: str, severity: str, data: dict[str, Any]) -> str:
    header = f"[{severity.upper()}] {event}: {message}"
    if not data:
        return header
    try:
        details = json.dumps(data, default=str, ensure_ascii=False, indent=2)
    except Exception:
        details = str(data)
    return f"{header}\n{details}"
