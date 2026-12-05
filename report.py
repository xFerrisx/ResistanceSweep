"""Standalone report CLI.

Examples
--------
    python report.py --mode demo --since 7d
    python report.py --mode live --since 2024-01-01
    python report.py --backtest-dir results/backtest_20260101_120000
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from alerts import AlertManager
from config import Settings, load_settings
from reporter import (
    build_backtest_dir_report,
    build_live_report,
    generate_report,
    parse_since,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a resistance-sweep report")
    parser.add_argument("--mode", choices=["demo", "live", "backtest"], default="demo")
    parser.add_argument("--since", default=None, help="e.g. 7d, 24h, 90m, or ISO UTC")
    parser.add_argument("--until", default=None, help="ISO UTC timestamp")
    parser.add_argument("--backtest-dir", default=None)
    parser.add_argument("--state", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--send-alert",
        action="store_true",
        help="send the compact digest through the configured alert channels",
    )
    args = parser.parse_args(argv)

    try:
        # Backtest mode avoids requiring demo/live API keys for report-only work.
        settings = load_settings(trading_mode="backtest")
        since = parse_since(args.since) if args.since else None
        # `--until` should normally be an ISO instant; parse_since still accepts
        # the same compact forms for convenience.
        until = parse_since(args.until) if args.until else None
        if args.state or args.log:
            overrides = {}
            if args.state:
                overrides["state_file"] = Path(args.state).expanduser().resolve()
            if args.log:
                overrides["log_file"] = Path(args.log).expanduser().resolve()
            settings = settings.model_copy(update=overrides)

        if args.backtest_dir:
            data = build_backtest_dir_report(
                args.backtest_dir,
                mode="backtest",
                since=since,
                until=until,
            )
        elif args.mode == "backtest":
            print("--mode backtest requires --backtest-dir", file=sys.stderr)
            return 2
        else:
            data = build_live_report(
                settings,
                mode=args.mode,
                since=since,
                until=until,
                log_path=args.log,
            )
        output_dir = Path(args.output_dir) if args.output_dir else settings.resolved_report_dir()
        artifacts = generate_report(data, output_dir=output_dir)
    except Exception as exc:
        print(f"Report error: {exc}", file=sys.stderr)
        return 2

    print(artifacts.digest)
    print()
    print(f"Markdown: {artifacts.markdown_path}")
    print(f"JSON:     {artifacts.json_path}")
    print(f"Digest:   {artifacts.digest_path}")

    if args.send_alert:
        try:
            asyncio.run(_send_alert(settings, artifacts.digest, artifacts))
        except Exception as exc:
            print(f"Alert delivery error: {exc}", file=sys.stderr)
            return 1
    return 0


async def _send_alert(settings: Settings, digest: str, artifacts) -> None:
    alerts = AlertManager(settings)
    await alerts.start()
    try:
        await alerts.notify(
            "report",
            digest,
            severity="info",
            trigger="cli",
            markdown_path=str(artifacts.markdown_path),
            json_path=str(artifacts.json_path),
        )
    finally:
        await alerts.close()


if __name__ == "__main__":
    raise SystemExit(main())
