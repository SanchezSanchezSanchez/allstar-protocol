#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Unified Activity Logger

Append-only JSONL activity stream for all protocol components.
Any agent or engine can log events. The dashboard reads them.

Usage:
    python activity_log.py log --agent gemini --action "task_claimed" --detail "Claimed task 3" [--level info]
    python activity_log.py read [--limit 100]
    python activity_log.py tail [--lines 20]
"""

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL_ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = PROTOCOL_ROOT / "activity_log.jsonl"

VALID_LEVELS = {"info", "warn", "error"}


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def log_activity(agent: str, action: str, detail: str = "", level: str = "info"):
    """Append a single activity entry to the JSONL log.

    Uses fcntl exclusive lock to prevent interleaved writes from
    multiple concurrent processes.
    """
    if level not in VALID_LEVELS:
        raise ValueError(f"Invalid level '{level}'. Must be one of: {', '.join(sorted(VALID_LEVELS))}")

    entry = {
        "timestamp": _now_iso(),
        "agent": agent,
        "action": action,
        "detail": detail,
        "level": level,
    }

    line = json.dumps(entry, separators=(",", ":")) + "\n"

    fd = os.open(str(LOG_FILE), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, line.encode())
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    return entry


def read_activity(limit: int = 100) -> list[dict]:
    """Read the last N activity entries from the log."""
    if not LOG_FILE.exists():
        return []

    entries = []
    with open(LOG_FILE, "r") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_SH)
        try:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    return entries[-limit:]


def read_activity_filtered(
    agent=None,
    action=None,
    level=None,
    since=None,
    limit: int = 100,
) -> list[dict]:
    """Read activity entries with optional filtering.

    Args:
        agent: Filter by agent name (exact match).
        action: Filter by action string (substring match).
        level: Filter by level ('info', 'warn', 'error').
        since: ISO 8601 timestamp — only return entries at or after this time.
        limit: Maximum number of entries to return (applied after filtering).

    Returns:
        List of matching activity entries, oldest-first, capped at limit.
    """
    if not LOG_FILE.exists():
        return []

    entries = []
    with open(LOG_FILE, "r") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_SH)
        try:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if agent and e.get("agent") != agent:
                    continue
                if action and action not in e.get("action", ""):
                    continue
                if level and e.get("level") != level:
                    continue
                if since and e.get("timestamp", "") < since:
                    continue

                entries.append(e)
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    return entries[-limit:]


def activity_count() -> int:
    """Return total number of activity entries without loading all data."""
    if not LOG_FILE.exists():
        return 0
    with open(LOG_FILE, "r") as f:
        return sum(1 for line in f if line.strip())


# ── CLI ──────────────────────────────────────────────────────────────────────

def cli_log(args):
    entry = log_activity(
        agent=args.agent,
        action=args.action,
        detail=args.detail or "",
        level=args.level or "info",
    )
    print(f"Logged: [{entry['level']}] {entry['agent']} — {entry['action']}")


def cli_read(args):
    entries = read_activity(limit=args.limit)
    if not entries:
        print("No activity logged.")
        return
    for e in entries:
        ts = e.get("timestamp", "?")[:19]
        level = e.get("level", "info").upper()
        agent = e.get("agent", "?")
        action = e.get("action", "?")
        detail = e.get("detail", "")
        line = f"[{ts}] [{level:5s}] {agent}: {action}"
        if detail:
            line += f" — {detail}"
        print(line)


def cli_tail(args):
    entries = read_activity(limit=args.lines)
    if not entries:
        print("No activity logged.")
        return
    for e in entries:
        ts = e.get("timestamp", "?")[:19]
        level = e.get("level", "info").upper()
        agent = e.get("agent", "?")
        action = e.get("action", "?")
        detail = e.get("detail", "")
        line = f"[{ts}] [{level:5s}] {agent}: {action}"
        if detail:
            line += f" — {detail}"
        print(line)


def main():
    parser = argparse.ArgumentParser(
        description="ALLSTAR PROTOCOL — Activity Logger",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_log = sub.add_parser("log", help="Log an activity")
    p_log.add_argument("--agent", required=True, help="Agent name")
    p_log.add_argument("--action", required=True, help="Action performed")
    p_log.add_argument("--detail", help="Additional detail")
    p_log.add_argument("--level", choices=sorted(VALID_LEVELS), default="info")
    p_log.set_defaults(func=cli_log)

    p_read = sub.add_parser("read", help="Read activity log")
    p_read.add_argument("--limit", type=int, default=100, help="Max entries to show")
    p_read.set_defaults(func=cli_read)

    p_tail = sub.add_parser("tail", help="Tail activity log")
    p_tail.add_argument("--lines", type=int, default=20, help="Number of entries")
    p_tail.set_defaults(func=cli_tail)

    args = parser.parse_args()
    try:
        args.func(args)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
