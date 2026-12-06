"""Zero-dependency local dashboard server for the resistance-sweep bot.

Run standalone::

    python dashboard.py --port 8080

Or enable it beside the bot::

    DASHBOARD_ENABLED=true python main.py

Trading views are read-only. The server serves ``dashboard/index.html`` and reads
the same state, JSONL event log, and reports directory as the bot; it never talks
to the exchange or mutates trading state. The only write is the local log-view
watermark used by the Clear Logs button, which never deletes the audit log.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from config import Settings, load_settings
from state_store import BotState

PROJECT_ROOT = Path(__file__).resolve().parent
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
INDEX_FILE = DASHBOARD_DIR / "index.html"


@dataclass
class DashboardService:
    """Read-only view over the bot's local runtime files.

    ``clear_logs`` is deliberately a *view* watermark: it hides prior events
    from the dashboard while leaving the JSONL audit log on disk intact.
    """

    settings: Settings
    state_path: Path
    log_path: Path
    report_dir: Path
    _cleared_before: datetime | None = field(default=None, init=False)
    _clear_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        marker = self.clear_marker_path()
        if not marker.exists():
            return
        try:
            self._cleared_before = _parse_timestamp(marker.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            self._cleared_before = None

    def clear_marker_path(self) -> Path:
        return self.log_path.parent / ".dashboard_clear"

    def clear_logs(self) -> dict[str, Any]:
        """Hide events up to now from the dashboard without deleting audit data."""

        now = datetime.now(UTC)
        marker = self.clear_marker_path()
        marker.parent.mkdir(parents=True, exist_ok=True)
        temporary = marker.with_name(marker.name + ".tmp")
        temporary.write_text(now.isoformat(), encoding="utf-8")
        temporary.replace(marker)
        with self._clear_lock:
            self._cleared_before = now
        return {
            "cleared_at": now.isoformat(),
            "audit_log_retained": True,
            "log_file": str(self._active_log_path() or self.log_path),
        }

    # --------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        state, state_error = self._load_state()
        now = datetime.now(UTC)
        events = self._tail_events(250)
        last_log_at = _event_time(events[-1]) if events else None
        mode = state.mode if state is not None else self.settings.trading_mode
        symbols = list(self.settings.symbols)
        risk = self._risk_payload()

        if state is None:
            equity = 0.0
            available = 0.0
            daily = _empty_daily(self.settings.daily_drawdown_limit * 100.0)
            session = {"net_pnl": 0.0, "net_pnl_pct": 0.0, "starting_equity": 0.0}
            open_positions: list[dict[str, Any]] = []
            pending_orders: list[dict[str, Any]] = []
            win_rate = 0.0
            heartbeat = None
            status = "STOPPED"
            age_seconds = None
            funnel: dict[str, Any] = {}
            recent_closed: list[dict[str, Any]] = []
            consecutive_losses = 0
            cooldown_until = None
            kill_switch_until = None
            reconcile_required = False
            last_report_at = None
            last_available = 0.0
        else:
            equity = _state_equity(state)
            available = _float(state.last_available, equity)
            daily = self._daily_stats(state, now, equity)
            session = _session_stats(state, equity)
            open_positions, pending_orders = _trade_payloads(state)
            closed = sorted(
                (trade for trade in state.closed_trades if trade.closed_at is not None),
                key=lambda trade: _aware(trade.closed_at),  # type: ignore[arg-type]
                reverse=True,
            )
            win_rate = (
                100.0 * sum(1 for trade in closed if trade.realized_pnl > 0) / len(closed)
                if closed
                else 0.0
            )
            heartbeat = state.last_heartbeat or state.updated_at
            age_seconds = max(0.0, (now - _aware(heartbeat)).total_seconds())
            status = _status_label(
                age_seconds,
                self.settings.dashboard_stale_seconds,
                self.settings.dashboard_stopped_seconds,
                state_error,
            )
            funnel = state.funnel.as_dict()
            recent_closed = [_trade_payload(trade) for trade in closed[:10]]
            consecutive_losses = state.consecutive_losses
            cooldown_until = _iso(state.cooldown_until)
            kill_switch_until = _iso(state.kill_switch_until)
            reconcile_required = state.reconcile_required
            last_report_at = _iso(state.last_report_at)
            last_available = available

        next_close = _next_candle_close(now)
        latest_by_symbol = _latest_signal_by_symbol(events)
        positions_by_symbol = {item["symbol"]: item for item in open_positions}
        orders_by_symbol: dict[str, list[dict[str, Any]]] = {}
        for order in pending_orders:
            orders_by_symbol.setdefault(order["symbol"], []).append(order)

        watchlist = []
        for symbol in symbols:
            latest = latest_by_symbol.get(symbol, {})
            if not latest and state is not None and state.funnel.last_symbol == symbol:
                latest = {
                    "outcome": state.funnel.last_outcome,
                    "side": None,
                    "ts": (
                        state.funnel.last_evaluation_at.isoformat()
                        if state.funnel.last_evaluation_at
                        else None
                    ),
                }
            watchlist.append(
                {
                    "symbol": symbol,
                    "base": symbol.split("/", 1)[0],
                    "latest_candle": latest.get("candle_open"),
                    "latest_outcome": latest.get("outcome"),
                    "latest_side": latest.get("side"),
                    "latest_event_at": latest.get("ts"),
                    "position": positions_by_symbol.get(symbol),
                    "orders": orders_by_symbol.get(symbol, []),
                }
            )

        return {
            "generated_at": now.isoformat(),
            "status": status,
            "mode": mode,
            "mode_label": str(mode).upper(),
            "heartbeat": _iso(heartbeat),
            "heartbeat_age_seconds": round(age_seconds, 1) if age_seconds is not None else None,
            "last_log_at": _iso(last_log_at),
            "logs_cleared_at": _iso(self._cleared_before),
            "state_error": state_error,
            "symbols": watchlist,
            "configured_symbols": symbols,
            "risk": risk,
            "account": {
                "equity": round(equity, 8),
                "available": round(available, 8),
                "last_available": round(last_available, 8),
            },
            "daily": daily,
            "session": session,
            "win_rate_pct": round(win_rate, 2),
            "positions": {
                "open_count": len(open_positions),
                "max": self.settings.max_concurrent_positions,
                "items": open_positions,
            },
            "pending_orders": pending_orders,
            "recent_closed_trades": recent_closed,
            "risk_state": {
                "consecutive_losses": consecutive_losses,
                "cooldown_until": cooldown_until,
                "kill_switch_until": kill_switch_until,
                "reconcile_required": reconcile_required,
            },
            "funnel": funnel,
            "next_candle_close": next_close.isoformat(),
            "seconds_to_close": max(0, int((next_close - now).total_seconds())),
            "last_report_at": last_report_at,
            "recent_events": events[-25:],
        }

    def logs(self, limit: int = 100) -> dict[str, Any]:
        limit = max(1, min(int(limit), 500))
        events = self._tail_events(limit)
        path = self._active_log_path()
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "log_file": str(path) if path else None,
            "logs_cleared_at": _iso(self._cleared_before),
            "count": len(events),
            "events": events,
        }

    def reports(self) -> dict[str, Any]:
        grouped: dict[str, dict[str, Any]] = {}
        if self.report_dir.exists():
            for path in self.report_dir.iterdir():
                if not path.is_file() or not path.name.startswith("report_"):
                    continue
                key = _report_key(path.name)
                if key is None:
                    continue
                item = grouped.setdefault(
                    key,
                    {
                        "id": key,
                        "files": {},
                        "modified": None,
                    },
                )
                suffix = path.suffix.lower().lstrip(".")
                if path.name.endswith("_digest.txt"):
                    kind = "digest"
                elif suffix in ("md", "markdown"):
                    kind = "markdown"
                elif suffix == "json":
                    kind = "json"
                else:
                    kind = suffix
                item["files"][kind] = path.name
                modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
                if item["modified"] is None or modified > item["modified"]:
                    item["modified"] = modified
                    item["size"] = path.stat().st_size

        reports = []
        for item in grouped.values():
            files = item["files"]
            reports.append(
                {
                    "id": item["id"],
                    "modified": (
                        item["modified"].isoformat()
                        if isinstance(item["modified"], datetime)
                        else None
                    ),
                    "markdown": files.get("markdown"),
                    "json": files.get("json"),
                    "digest": files.get("digest"),
                    "size": item.get("size", 0),
                }
            )
        reports.sort(key=lambda item: item["modified"] or "", reverse=True)
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "directory": str(self.report_dir),
            "reports": reports,
            "latest": reports[0] if reports else None,
        }

    def read_report(self, name: str) -> tuple[bytes, str, str]:
        safe_name = Path(name).name
        if safe_name != name:
            raise FileNotFoundError("invalid report name")
        path = (self.report_dir / safe_name).resolve()
        root = self.report_dir.resolve()
        if root != path.parent and root not in path.parents:
            raise FileNotFoundError("invalid report path")
        if not path.is_file():
            raise FileNotFoundError(safe_name)
        if path.name.endswith("_digest.txt"):
            content_type = "text/plain; charset=utf-8"
        elif path.suffix.lower() in (".md", ".markdown"):
            content_type = "text/markdown; charset=utf-8"
        elif path.suffix.lower() == ".json":
            content_type = "application/json; charset=utf-8"
        else:
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return path.read_bytes(), content_type, str(path)

    def index(self) -> bytes:
        return INDEX_FILE.read_bytes()

    # ------------------------------------------------------------- internals
    def _load_state(self) -> tuple[BotState | None, str | None]:
        if not self.state_path.exists():
            return None, f"state file not found: {self.state_path}"
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            return BotState.model_validate(raw), None
        except Exception as exc:
            return None, f"could not read state: {exc}"

    def _active_log_path(self) -> Path | None:
        if self.log_path.exists():
            return self.log_path
        candidates = [path for path in self.log_path.parent.glob("*.jsonl*") if path.is_file()]
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime)

    def _tail_events(self, limit: int) -> list[dict[str, Any]]:
        path = self._active_log_path()
        if path is None:
            return []
        events: list[dict[str, Any]] = []
        for line in _tail_lines(path, max(limit * 4, limit + 20)):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(value, dict):
                continue
            if self._cleared_before is not None:
                timestamp = _event_time(value)
                if timestamp is not None and timestamp <= self._cleared_before:
                    continue
            events.append(value)
        return events[-limit:]

    def _risk_payload(self) -> dict[str, Any]:
        return {
            "risk_per_trade": self.settings.risk_per_trade,
            "max_leverage": self.settings.max_leverage,
            "max_concurrent_positions": self.settings.max_concurrent_positions,
            "enable_short_strategy": self.settings.enable_short_strategy,
            "enable_long_strategy": self.settings.enable_long_strategy,
            "daily_drawdown_limit": self.settings.daily_drawdown_limit,
            "daily_drawdown_limit_pct": self.settings.daily_drawdown_limit * 100.0,
            "max_consecutive_losses": self.settings.max_consecutive_losses,
            "loss_cooldown_hours": self.settings.loss_cooldown_hours,
            "confirmation_mode": self.settings.confirmation_mode,
            "entry_timeframe": self.settings.entry_timeframe,
            "htf_timeframe": self.settings.htf_timeframe,
        }

    def _daily_stats(self, state: BotState, now: datetime, equity: float) -> dict[str, Any]:
        cutoff = now - timedelta(hours=24)
        points = sorted(
            (point for point in state.equity_history if _aware(point.timestamp) >= cutoff),
            key=lambda point: _aware(point.timestamp),
        )
        starting = points[0].equity if points else equity
        peak = max((point.equity for point in points), default=equity)
        net = equity - starting
        drawdown = ((equity / peak) - 1.0) * 100.0 if peak > 0 else 0.0
        last = points[-1] if points else None
        return {
            "starting_equity": round(starting, 8),
            "peak_equity": round(peak, 8),
            "current_equity": round(equity, 8),
            "net_pnl": round(net, 8),
            "net_pnl_pct": round((net / starting * 100.0) if starting else 0.0, 4),
            "realized_pnl": round(
                state.last_realized_pnl
                if state.last_realized_pnl
                else (last.realized_pnl if last else 0.0),
                8,
            ),
            "unrealized_pnl": round(
                state.last_unrealized_pnl
                if state.last_unrealized_pnl
                else (last.unrealized_pnl if last else 0.0),
                8,
            ),
            "drawdown_pct": round(drawdown, 4),
            "limit_pct": self.settings.daily_drawdown_limit * 100.0,
            "halt_until": _iso(state.kill_switch_until),
            "points": len(points),
        }


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class DashboardHandler(BaseHTTPRequestHandler):
    service: DashboardService
    server_version = "ResistanceSweepDashboard/1.0"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path in ("/", "/index.html"):
                self._send_bytes(self.service.index(), "text/html; charset=utf-8")
                return
            if path == "/api/status":
                self._send_json(self.service.status())
                return
            if path == "/api/logs":
                query = parse_qs(parsed.query)
                limit = _int(query.get("limit", ["100"])[0], 100)
                self._send_json(self.service.logs(limit))
                return
            if path == "/api/reports":
                self._send_json(self.service.reports())
                return
            if path.startswith("/api/reports/"):
                name = path[len("/api/reports/") :]
                content, content_type, resolved = self.service.read_report(name)
                self._send_bytes(content, content_type, extra={"X-Report-Path": resolved})
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            self._send_json({"error": "not_found", "path": path}, status=404)
        except FileNotFoundError as exc:
            self._send_json({"error": "not_found", "detail": str(exc)}, status=404)
        except BrokenPipeError:
            return
        except Exception as exc:
            self._send_json(
                {"error": "dashboard_error", "detail": str(exc)},
                status=500,
            )

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if unquote(parsed.path) == "/api/logs/clear":
            try:
                self._send_json(self.service.clear_logs())
            except OSError as exc:
                self._send_json(
                    {"error": "clear_logs_failed", "detail": str(exc)},
                    status=500,
                )
            return
        self._send_json({"error": "read_only"}, status=405)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep the bot's structured JSON console clean.
        return

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        *,
        status: int = 200,
        extra: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


@dataclass
class DashboardHandle:
    server: ThreadingHTTPServer
    thread: threading.Thread
    host: str
    port: int

    @property
    def url(self) -> str:
        host = "localhost" if self.host in ("127.0.0.1", "::1", "0.0.0.0") else self.host
        return f"http://{host}:{self.port}"

    def start(self) -> DashboardHandle:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def create_server(
    service: DashboardService,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> DashboardHandle:
    handler_class = type(
        "BoundDashboardHandler",
        (DashboardHandler,),
        {"service": service},
    )
    server = ThreadingHTTPServer((host, port), handler_class)
    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever,
        name="dashboard-http",
        daemon=True,
    )
    return DashboardHandle(
        server=server,
        thread=thread,
        host=host,
        port=actual_port,
    )


def start_dashboard(
    settings: Settings,
    *,
    host: str | None = None,
    port: int | None = None,
) -> DashboardHandle:
    service = DashboardService(
        settings=settings,
        state_path=settings.resolved_state_file(),
        log_path=settings.resolved_log_file(),
        report_dir=settings.resolved_report_dir(),
    )
    handle = create_server(
        service,
        host=host or settings.dashboard_host,
        port=port or settings.dashboard_port,
    )
    return handle.start()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _status_label(
    age_seconds: float,
    stale_seconds: int,
    stopped_seconds: int,
    state_error: str | None,
) -> str:
    if state_error is not None:
        return "STOPPED"
    if age_seconds <= stale_seconds:
        return "RUNNING"
    if age_seconds <= stopped_seconds:
        return "STALE"
    return "STOPPED"


def _state_equity(state: BotState) -> float:
    if state.last_equity is not None and state.last_equity > 0:
        return float(state.last_equity)
    if state.equity_history:
        return float(state.equity_history[-1].equity)
    return 0.0


def _session_stats(state: BotState, equity: float) -> dict[str, Any]:
    points = sorted(state.equity_history, key=lambda point: _aware(point.timestamp))
    starting = points[0].equity if points else equity
    net = equity - starting
    return {
        "starting_equity": round(starting, 8),
        "net_pnl": round(net, 8),
        "net_pnl_pct": round((net / starting * 100.0) if starting else 0.0, 4),
    }


def _empty_daily(limit_pct: float) -> dict[str, Any]:
    return {
        "starting_equity": 0.0,
        "peak_equity": 0.0,
        "current_equity": 0.0,
        "net_pnl": 0.0,
        "net_pnl_pct": 0.0,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "drawdown_pct": 0.0,
        "limit_pct": limit_pct,
        "halt_until": None,
        "points": 0,
    }


def _trade_payloads(state: BotState) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    positions: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    for trade in state.open_trades.values():
        payload = _trade_payload(trade)
        if trade.status == "open":
            positions.append(payload)
        for order in payload["orders"]:
            orders.append(order)
        if trade.status == "pending_entry" and trade.entry_order_id:
            orders.append(
                {
                    "id": trade.entry_order_id,
                    "symbol": trade.symbol,
                    "side": trade.side,
                    "kind": "entry",
                    "price": trade.signal_entry_reference,
                    "qty": trade.qty,
                    "status": "pending",
                    "trade_id": trade.id,
                }
            )
    return positions, orders


def _trade_payload(trade: Any) -> dict[str, Any]:
    orders: list[dict[str, Any]] = []
    if trade.sl_order_id:
        orders.append(
            {
                "id": trade.sl_order_id,
                "symbol": trade.symbol,
                "side": trade.side,
                "kind": "stop_loss",
                "price": trade.stop_price,
                "qty": trade.remaining_qty,
                "status": "tracked",
                "trade_id": trade.id,
            }
        )
    if trade.be_stop_order_id:
        orders.append(
            {
                "id": trade.be_stop_order_id,
                "symbol": trade.symbol,
                "side": trade.side,
                "kind": "breakeven_stop",
                "price": trade.breakeven_price,
                "qty": trade.remaining_qty,
                "status": "tracked",
                "trade_id": trade.id,
            }
        )
    if trade.tp1_order_id and not trade.tp1_hit:
        orders.append(
            {
                "id": trade.tp1_order_id,
                "symbol": trade.symbol,
                "side": trade.side,
                "kind": "tp1",
                "price": trade.tp1_price,
                "qty": trade.tp1_qty,
                "status": "tracked",
                "trade_id": trade.id,
            }
        )
    if trade.tp2_order_id:
        orders.append(
            {
                "id": trade.tp2_order_id,
                "symbol": trade.symbol,
                "side": trade.side,
                "kind": "tp2",
                "price": trade.tp2_price,
                "qty": trade.tp2_qty,
                "status": "tracked",
                "trade_id": trade.id,
            }
        )
    return {
        "id": trade.id,
        "symbol": trade.symbol,
        "base": trade.symbol.split("/", 1)[0],
        "status": trade.status,
        "side": trade.side,
        "opened_at": _iso(trade.opened_at),
        "signal_time": _iso(trade.signal_time),
        "last_update_at": _iso(trade.last_update_at),
        "entry_price": trade.entry_price,
        "qty": trade.qty,
        "remaining_qty": trade.remaining_qty,
        "initial_stop": trade.initial_stop,
        "stop_price": trade.stop_price,
        "tp1_price": trade.tp1_price,
        "tp2_price": trade.tp2_price,
        "breakeven_price": trade.breakeven_price,
        "tp1_hit": trade.tp1_hit,
        "entry_was_maker": trade.entry_was_maker,
        "last_mark_price": trade.last_mark_price,
        "unrealized_pnl": trade.unrealized_pnl,
        "realized_pnl": trade.realized_pnl,
        "r_multiple": trade.r_multiple,
        "close_reason": trade.close_reason,
        "needs_review": trade.needs_review,
        "orders": orders,
    }


def _latest_signal_by_symbol(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for event in reversed(events):
        if event.get("event") != "signal_evaluated":
            continue
        symbol = str(event.get("symbol") or "")
        if not symbol or symbol in result:
            continue
        result[symbol] = {
            "candle_open": event.get("candle_open"),
            "outcome": event.get("outcome"),
            "side": event.get("side"),
            "ts": event.get("ts"),
        }
    return result


def _next_candle_close(now: datetime, minutes: int = 15) -> datetime:
    seconds = minutes * 60
    epoch = now.timestamp()
    next_epoch = (int(epoch // seconds) + 1) * seconds
    return datetime.fromtimestamp(next_epoch, tz=UTC)


def _report_key(name: str) -> str | None:
    if not name.startswith("report_"):
        return None
    stem = name
    if stem.endswith("_digest.txt"):
        stem = stem[: -len("_digest.txt")]
    elif "." in stem:
        stem = stem.rsplit(".", 1)[0]
    return stem[len("report_") :]


def _tail_lines(path: Path, limit: int) -> list[str]:
    """Read at most the final ``limit`` lines without loading a 20MB log."""

    if limit <= 0:
        return []
    block_size = 64 * 1024
    chunks: list[bytes] = []
    newlines = 0
    with path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        while position > 0 and newlines <= limit:
            read_size = min(block_size, position)
            position -= read_size
            handle.seek(position)
            chunk = handle.read(read_size)
            chunks.append(chunk)
            newlines += chunk.count(b"\n")
    data = b"".join(reversed(chunks))
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[-limit:]


def _parse_timestamp(raw: str) -> datetime:
    value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return _aware(value)


def _event_time(event: dict[str, Any]) -> datetime | None:
    raw = event.get("ts") or event.get("timestamp")
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return _aware(value)


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _iso(value: datetime | None) -> str | None:
    return _aware(value).isoformat() if value is not None else None


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local read-only bot dashboard")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--reports", default=None)
    args = parser.parse_args(argv)
    host = args.host or "127.0.0.1"
    port = args.port or 8080

    try:
        # Report/dashboard-only mode must not require demo/live API keys.
        settings = load_settings(trading_mode="backtest")
        overrides: dict[str, Any] = {}
        if args.state:
            overrides["state_file"] = Path(args.state).expanduser().resolve()
        if args.log:
            overrides["log_file"] = Path(args.log).expanduser().resolve()
        if args.reports:
            overrides["report_dir"] = Path(args.reports).expanduser().resolve()
        if overrides:
            settings = settings.model_copy(update=overrides)
        host = args.host or settings.dashboard_host
        port = args.port if args.port is not None else settings.dashboard_port
        handle = start_dashboard(settings, host=host, port=port)
    except OSError as exc:
        print(f"Dashboard could not bind {host}:{port}: {exc}", flush=True)
        return 1
    except Exception as exc:
        print(f"Dashboard error: {exc}", flush=True)
        return 1

    print(f"Dashboard: {handle.url}")
    print("Read-only monitoring. Press Ctrl+C to stop.")
    try:
        while handle.thread.is_alive():
            handle.thread.join(timeout=1.0)
    except KeyboardInterrupt:
        print("\nStopping dashboard...")
    finally:
        handle.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
