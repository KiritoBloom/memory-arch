#!/usr/bin/env python3
"""Trigger Memory Arch sleep-time compute cycles from cron or Task Scheduler.

Works on Linux/macOS (crontab or systemd timers) and Windows (schtasks):

    python scripts/sleep_cron.py --mode http --horizon daily
    python scripts/sleep_cron.py --mode cli --horizon weekly
    python scripts/sleep_cron.py --print-crontab --print-schtasks

Python 3.9+ standard library only. No third-party dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

OK_STATUSES = ("completed", "deferred", "dry_run")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Trigger a Memory Arch sleep cycle from cron, systemd, or schtasks.",
    )
    parser.add_argument("--mode", choices=("http", "cli"), default="http")
    parser.add_argument("--url", default="http://127.0.0.1:8787")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--binary", default="memory-arch")
    parser.add_argument("--db", default="memory-arch.sqlite")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--horizon", choices=("daily", "weekly", "full"), default="daily")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--print-crontab", action="store_true")
    parser.add_argument("--print-schtasks", action="store_true")
    return parser


def script_command(args: argparse.Namespace, horizon: str, style: str) -> list[str]:
    parts = [
        sys.executable,
        os.path.abspath(__file__),
        "--mode",
        args.mode,
        "--horizon",
        horizon,
        "--namespace",
        args.namespace,
    ]
    if args.mode == "http":
        parts.extend(["--url", args.url])
        if style == "cron":
            parts.extend(["--api-key", '"${MEMORY_ARCH_API_KEY:-}"'])
        elif args.api_key:
            parts.extend(["--api-key", args.api_key])
    else:
        parts.extend(["--binary", args.binary, "--db", args.db])
    if args.no_llm:
        parts.append("--no-llm")
    if args.force:
        parts.append("--force")
    return parts


def quote_posix(part: str) -> str:
    if part.startswith('"') and part.endswith('"'):
        return part
    if part and all(ch.isalnum() or ch in "-_./:=@%+" for ch in part):
        return part
    return "'" + part.replace("'", "'\\''") + "'"


def quote_windows(part: str) -> str:
    if part and any(ch in part for ch in " \t"):
        return '"' + part + '"'
    return part


def print_crontab(args: argparse.Namespace) -> None:
    daily = " ".join(quote_posix(p) for p in script_command(args, "daily", "cron"))
    weekly = " ".join(quote_posix(p) for p in script_command(args, "weekly", "cron"))
    print("# Memory Arch sleep cycles - paste into `crontab -e` on Linux/macOS")
    print("# Daily consolidation at 03:00 local time")
    print("0 3 * * * " + daily + " >> ~/.memory-arch-sleep.log 2>&1")
    print("# Weekly deep reflection every Sunday at 04:00 local time")
    print("0 4 * * 0 " + weekly + " >> ~/.memory-arch-sleep.log 2>&1")


def print_schtasks(args: argparse.Namespace) -> None:
    daily = " ".join(
        quote_windows(p) for p in script_command(args, "daily", "schtasks")
    ).replace('"', '\\"')
    weekly = " ".join(
        quote_windows(p) for p in script_command(args, "weekly", "schtasks")
    ).replace('"', '\\"')
    print("# Memory Arch sleep cycles - run from an elevated Windows shell")
    print("# Daily consolidation at 03:00 local time")
    print(
        'schtasks /Create /F /TN "MemoryArch\\SleepDaily" /SC DAILY /ST 03:00 /TR "%s"'
        % daily
    )
    print("# Weekly deep reflection every Sunday at 04:00 local time")
    print(
        'schtasks /Create /F /TN "MemoryArch\\SleepWeekly" /SC WEEKLY /D SUN '
        '/ST 04:00 /TR "%s"' % weekly
    )
    print("# Set MEMORY_ARCH_API_KEY in the system environment if your daemon requires auth.")


def run_http(args: argparse.Namespace, api_key: str | None) -> int:
    endpoint = args.url.rstrip("/") + "/v1/sleep"
    payload = {
        "namespace": args.namespace,
        "horizon": args.horizon,
        "trigger": "cron",
        "force": args.force,
        "dry_run": args.dry_run,
        "use_llm": not args.no_llm,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print("sleep trigger failed: HTTP %s %s" % (exc.code, exc.reason), file=sys.stderr)
        if detail.strip():
            try:
                print(json.dumps(json.loads(detail), indent=2, sort_keys=True), file=sys.stderr)
            except json.JSONDecodeError:
                print(detail, file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print("sleep trigger failed: cannot reach %s: %s" % (endpoint, exc.reason), file=sys.stderr)
        return 1
    except OSError as exc:
        print("sleep trigger failed: request to %s failed: %s" % (endpoint, exc), file=sys.stderr)
        return 1

    if not raw.strip():
        print(json.dumps({}, indent=2))
        return 0

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        print("sleep trigger failed: invalid JSON response: %s" % exc, file=sys.stderr)
        return 1

    print(json.dumps(parsed, indent=2, sort_keys=True))
    if isinstance(parsed, dict):
        status = parsed.get("status")
        if isinstance(status, str) and status not in OK_STATUSES:
            print("sleep cycle reported status %r" % status, file=sys.stderr)
            return 1
    return 0


def run_cli(args: argparse.Namespace) -> int:
    command = [
        args.binary,
        "--db",
        args.db,
        "sleep",
        "run",
        "--namespace",
        args.namespace,
        "--horizon",
        args.horizon,
        "--trigger",
        "cron",
    ]
    if args.force:
        command.append("--force")
    if args.dry_run:
        command.append("--dry-run")
    if args.no_llm:
        command.append("--no-llm")

    try:
        completed = subprocess.run(command)
    except FileNotFoundError:
        print("sleep trigger failed: binary not found: %s" % args.binary, file=sys.stderr)
        return 127
    except OSError as exc:
        print("sleep trigger failed: %s" % exc, file=sys.stderr)
        return 1
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.print_crontab or args.print_schtasks:
        if args.print_crontab:
            print_crontab(args)
        if args.print_schtasks:
            if args.print_crontab:
                print()
            print_schtasks(args)
        return 0

    api_key = args.api_key or os.environ.get("MEMORY_ARCH_API_KEY")
    if args.mode == "http":
        return run_http(args, api_key)
    return run_cli(args)


if __name__ == "__main__":
    sys.exit(main())
