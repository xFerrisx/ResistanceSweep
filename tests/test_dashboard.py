from __future__ import annotations

import json
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

from config import Settings
from dashboard import DashboardService, create_server
from state_store import BotState, EquityPoint, StateStore, Trade


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        trading_mode="backtest",
        symbols="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT",
        state_file=tmp_path / "state.json",
        log_file=tmp_path / "bot.jsonl",
        report_dir=tmp_path / "reports",
        dashboard_stale_seconds=30,
        dashboard_stopped_seconds=300,
        _env_file=None,
    )


def make_state(tmp_path: Path) -> StateStore:
    now = datetime.now(UTC)
    store = StateStore(tmp_path / "state.json")
    state = BotState(
        mode="demo",
        last_heartbeat=now,
        last_equity=1010.0,
        last_available=800.0,
        last_realized_pnl=5.0,
        last_unrealized_pnl=10.0,
        equity_history=[
            EquityPoint(timestamp=now - timedelta(hours=2), equity=1000.0),
            EquityPoint(timestamp=now - timedelta(minutes=5), equity=1010.0),
        ],
    )
    state.open_trades["t1"] = Trade(
        id="t1",
        symbol="BTC/USDT:USDT",
        status="open",
        entry_price=100.0,
        qty=1.0,
        remaining_qty=1.0,
        initial_stop=101.0,
        stop_price=101.0,
        tp1_price=98.5,
        tp2_price=97.2,
        tp1_qty=0.5,
        tp2_qty=0.5,
        breakeven_price=99.85,
        last_mark_price=99.0,
        unrealized_pnl=1.0,
        sl_order_id="sl-1",
        tp1_order_id="tp1-1",
        tp2_order_id="tp2-1",
    )
    state.closed_trades.append(
        Trade(
            id="t0",
            symbol="ETH/USDT:USDT",
            status="closed",
            close_reason="take_profit_2",
            opened_at=now - timedelta(hours=3),
            closed_at=now - timedelta(hours=1),
            entry_price=2000.0,
            qty=1.0,
            remaining_qty=0.0,
            realized_pnl=5.0,
            tp1_hit=True,
        )
    )
    state.funnel.record_outcome("signal", symbol="BTC/USDT:USDT")
    state.funnel.record_entry(used_market=False, symbol="BTC/USDT:USDT")
    store.save(state)
    return store


def write_logs(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    rows = [
        {
            "ts": (now - timedelta(minutes=3)).isoformat(),
            "level": "INFO",
            "event": "signal_evaluated",
            "message": "15m confirmation candle evaluated",
            "symbol": "BTC/USDT:USDT",
            "outcome": "signal",
            "candle_open": (now - timedelta(minutes=15)).isoformat(),
        },
        {
            "ts": (now - timedelta(minutes=2)).isoformat(),
            "level": "INFO",
            "event": "entry_executed",
            "message": "short entry filled",
            "symbol": "BTC/USDT:USDT",
            "trade_id": "t1",
            "qty": 1.0,
        },
        {
            "ts": (now - timedelta(minutes=1)).isoformat(),
            "level": "WARNING",
            "event": "margin_mode_warning",
            "message": "UTA margin mode warning",
            "symbol": "BTC/USDT:USDT",
            "error": "unified account",
        },
    ]
    (tmp_path / "bot.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def write_reports(tmp_path: Path) -> Path:
    reports = tmp_path / "reports"
    reports.mkdir()
    stamp = "20260101_000000"
    (reports / f"report_{stamp}.md").write_text("# Test report\nNet PnL $10.\n", encoding="utf-8")
    (reports / f"report_{stamp}.json").write_text(
        json.dumps({"overall": {"net_pnl": 10.0}}), encoding="utf-8"
    )
    (reports / f"report_{stamp}_digest.txt").write_text("digest\n", encoding="utf-8")
    return reports


def test_dashboard_status_logs_and_reports(tmp_path) -> None:
    settings = make_settings(tmp_path)
    make_state(tmp_path)
    write_logs(tmp_path)
    write_reports(tmp_path)
    service = DashboardService(
        settings=settings,
        state_path=settings.resolved_state_file(),
        log_path=settings.resolved_log_file(),
        report_dir=settings.resolved_report_dir(),
    )

    status = service.status()
    assert status["status"] == "RUNNING"
    assert status["mode"] == "demo"
    assert status["account"]["equity"] == 1010.0
    assert status["account"]["available"] == 800.0
    assert status["positions"]["open_count"] == 1
    assert status["daily"]["net_pnl"] == 10.0
    assert status["daily"]["drawdown_pct"] == 0.0
    assert len(status["symbols"]) == 3
    btc = next(item for item in status["symbols"] if item["base"] == "BTC")
    assert btc["latest_outcome"] == "signal"
    assert btc["position"]["entry_price"] == 100.0
    assert btc["position"]["unrealized_pnl"] == 1.0
    assert {order["kind"] for order in btc["orders"]} == {
        "stop_loss",
        "tp1",
        "tp2",
    }
    assert status["next_candle_close"]
    assert status["funnel"]["signals"] == 1

    logs = service.logs(limit=2)
    assert logs["count"] == 2
    assert logs["events"][-1]["event"] == "margin_mode_warning"

    reports = service.reports()
    assert len(reports["reports"]) == 1
    assert reports["latest"]["id"] == "20260101_000000"
    content, content_type, _ = service.read_report("report_20260101_000000.md")
    assert b"Test report" in content
    assert "markdown" in content_type


def test_dashboard_clear_logs_hides_old_events_but_retains_audit_file(tmp_path) -> None:
    settings = make_settings(tmp_path)
    write_logs(tmp_path)
    service = DashboardService(
        settings=settings,
        state_path=settings.resolved_state_file(),
        log_path=settings.resolved_log_file(),
        report_dir=settings.resolved_report_dir(),
    )
    assert service.logs(100)["count"] == 3

    result = service.clear_logs()
    assert result["audit_log_retained"] is True
    assert service.clear_marker_path().exists()
    assert service.logs(100)["count"] == 0

    newer = datetime.now(UTC) + timedelta(seconds=1)
    with (tmp_path / "bot.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "ts": newer.isoformat(),
                    "level": "INFO",
                    "event": "scan_cycle",
                    "message": "new event after clear",
                    "symbol": "ETH/USDT:USDT",
                }
            )
            + "\n"
        )
    events = service.logs(100)
    assert events["count"] == 1
    assert events["events"][0]["event"] == "scan_cycle"

    # A fresh dashboard instance honors the persisted watermark.
    fresh = DashboardService(
        settings=settings,
        state_path=settings.resolved_state_file(),
        log_path=settings.resolved_log_file(),
        report_dir=settings.resolved_report_dir(),
    )
    assert fresh.logs(100)["count"] == 1


def test_dashboard_status_stale_and_stopped(tmp_path) -> None:
    settings = make_settings(tmp_path)
    store = make_state(tmp_path)
    service = DashboardService(
        settings=settings,
        state_path=settings.resolved_state_file(),
        log_path=settings.resolved_log_file(),
        report_dir=settings.resolved_report_dir(),
    )
    state = store.load()
    state.last_heartbeat = datetime.now(UTC) - timedelta(seconds=90)
    store.save(state)
    assert service.status()["status"] == "STALE"

    state.last_heartbeat = datetime.now(UTC) - timedelta(seconds=600)
    store.save(state)
    assert service.status()["status"] == "STOPPED"


def test_dashboard_http_server_serves_assets_and_apis(tmp_path) -> None:
    settings = make_settings(tmp_path)
    make_state(tmp_path)
    write_logs(tmp_path)
    write_reports(tmp_path)
    service = DashboardService(
        settings=settings,
        state_path=settings.resolved_state_file(),
        log_path=settings.resolved_log_file(),
        report_dir=settings.resolved_report_dir(),
    )
    handle = create_server(service, host="127.0.0.1", port=0)
    handle.start()
    base = f"http://127.0.0.1:{handle.port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as response:
            html = response.read().decode("utf-8")
        assert "RESISTANCE SWEEP" in html
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as response:
            status = json.loads(response.read())
        assert status["status"] == "RUNNING"
        with urllib.request.urlopen(f"{base}/api/logs?limit=1", timeout=5) as response:
            logs = json.loads(response.read())
        assert logs["count"] == 1
        with urllib.request.urlopen(f"{base}/api/reports", timeout=5) as response:
            reports = json.loads(response.read())
        assert reports["latest"]["json"] == "report_20260101_000000.json"
        with urllib.request.urlopen(
            f"{base}/api/reports/report_20260101_000000.json", timeout=5
        ) as response:
            report = json.loads(response.read())
        assert report["overall"]["net_pnl"] == 10.0

        request = urllib.request.Request(f"{base}/api/logs/clear", method="POST")
        with urllib.request.urlopen(request, timeout=5) as response:
            cleared = json.loads(response.read())
        assert cleared["audit_log_retained"] is True
        with urllib.request.urlopen(f"{base}/api/logs?limit=10", timeout=5) as response:
            logs_after = json.loads(response.read())
        assert logs_after["count"] == 0
        assert logs_after["logs_cleared_at"]
    finally:
        handle.stop()
