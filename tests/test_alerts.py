from __future__ import annotations

import json

import pytest

from alerts import AlertManager
from config import Settings


@pytest.mark.asyncio
async def test_structured_logger_writes_json_without_webhooks(tmp_path) -> None:
    settings = Settings(
        trading_mode="backtest",
        log_file=tmp_path / "bot.jsonl",
        log_level="INFO",
        _env_file=None,
    )
    manager = AlertManager(settings)
    await manager.start()
    await manager.notify("unit_test", "hello", symbol="BTC/USDT:USDT", value=3)
    await manager.close()

    lines = (tmp_path / "bot.jsonl").read_text(encoding="utf-8").splitlines()
    payload = json.loads(lines[-1])
    assert payload["event"] == "unit_test"
    assert payload["message"] == "hello"
    assert payload["symbol"] == "BTC/USDT:USDT"
    assert payload["value"] == 3
