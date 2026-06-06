#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — File-Based Message Bus

Filesystem-native IPC for multi-agent coordination.
No external dependencies. Atomic writes. Poll-based watching.

Usage:
    python message_bus.py send --from claude-lead --to gemini --type task --subject "Run tests" --body "Execute full suite"
    python message_bus.py read --agent gemini
    python message_bus.py read --agent gemini --all
    python message_bus.py watch --agent gemini
    python message_bus.py drop --agent gemini --task-id 42 --content "Tests passed"
    python message_bus.py collect
    python message_bus.py collect --task-id 42
    python message_bus.py clear --agent gemini
"""

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

try:
    from activity_log import log_activity
except ImportError:
    import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from activity_log import log_activity

# Root of the protocol tree — resolve relative to this file
PROTOCOL_ROOT = Path(__file__).resolve().parent.parent
INBOX_DIR = PROTOCOL_ROOT / "inbox"
OUTBOX_DIR = PROTOCOL_ROOT / "outbox"
TEMPLATE_PATH = PROTOCOL_ROOT / "templates" / "message_template.json"

# Valid message types
MESSAGE_TYPES = {"task", "result", "status", "shutdown", "chat", "direct"}

# Poll interval for watch mode (seconds)
WATCH_POLL_INTERVAL = 2.0


def _now_iso() -> str:
    """UTC timestamp in ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def _now_filename() -> str:
    """Timestamp safe for filenames: 20260314T062300Z"""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _agent_inbox(agent_name: str) -> Path:
    """Return (and ensure) the inbox directory for an agent."""
    inbox = INBOX_DIR / agent_name
    inbox.mkdir(parents=True, exist_ok=True)
    return inbox


def _read_marker(msg_path: Path) -> Path:
    """Return the .read marker path for a message file."""
    return msg_path.with_suffix(".read")


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON atomically: write to .tmp in same dir, then rename.

    os.rename is atomic on POSIX when src and dst are on the same
    filesystem, which is guaranteed here because we use the same dir.
    """
    fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp", prefix=".msg_", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, default=str)
            f.write("\n")
        os.rename(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically: write to .tmp in same dir, then rename."""
    fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp", prefix=".result_", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        os.rename(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def make_message(
    from_agent: str,
    to_agent: str,
    msg_type: str,
    subject: str,
    body: str,
    metadata: Optional[dict] = None,
) -> dict:
    """Build a canonical message dict."""
    if msg_type not in MESSAGE_TYPES:
        raise ValueError(
            f"Invalid message type '{msg_type}'. Must be one of: {MESSAGE_TYPES}"
        )
    return {
        "from": from_agent,
        "to": to_agent,
        "timestamp": _now_iso(),
        "type": msg_type,
        "subject": subject,
        "body": body,
        "metadata": metadata or {},
    }


# ── Core operations ──────────────────────────────────────────────


def send_message(
    from_agent: str,
    to_agent: str,
    msg_type: str,
    subject: str,
    body: str,
    metadata: Optional[dict] = None,
) -> Path:
    """Send a message to an agent's inbox. Returns the written file path."""
    msg = make_message(from_agent, to_agent, msg_type, subject, body, metadata)
    inbox = _agent_inbox(to_agent)
    filename = f"{_now_filename()}_{from_agent}.json"
    dest = inbox / filename
    _atomic_write_json(dest, msg)
    try:
        from message_archive import archive_sent
        archive_sent(msg)
    except Exception:
        pass  # Archive failure MUST NEVER break message delivery
    log_activity(from_agent, "message_sent", f"{msg_type} from {from_agent} to {to_agent}")
    return dest


def read_inbox(agent_name: str, unread_only: bool = True) -> list[dict]:
    """Read messages in an agent's inbox, oldest first.

    Args:
        agent_name: The agent whose inbox to read.
        unread_only: If True (default), only return messages without a
                     .read marker. Each returned message gets marked read.

    Returns:
        List of message dicts, sorted by filename (timestamp order).
    """
    import fcntl
    inbox = _agent_inbox(agent_name)
    messages = []
    
    # We use a lock file for the entire inbox to prevent race conditions
    lock_file = inbox / ".read_lock"
    lock_fd = os.open(str(lock_file), os.O_WRONLY | os.O_CREAT)
    
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        for f in sorted(inbox.glob("*.json")):
            marker = _read_marker(f)
            if unread_only and marker.exists():
                continue
            try:
                msg = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            # Include source path in metadata for reference
            msg["_file"] = str(f)
            messages.append(msg)
            # Mark as read
            if not marker.exists():
                marker.touch()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        
    return messages


def clear_inbox(agent_name: str) -> int:
    """Remove all messages and read markers from an agent's inbox."""
    inbox = _agent_inbox(agent_name)
    count = 0
    for f in inbox.iterdir():
        if f.suffix in (".json", ".read"):
            try:
                f.unlink()
                if f.suffix == ".json":
                    count += 1
            except OSError:
                pass
    return count


def watch_inbox(
    agent_name: str,
    callback: Callable[[dict, Path], Any],
    interval: float = WATCH_POLL_INTERVAL,
) -> None:
    """Poll an agent's inbox for new messages.

    Calls callback(message_dict, file_path) for each new (unread) message,
    then marks it read. Runs until interrupted or a shutdown message arrives.
    """
    inbox = _agent_inbox(agent_name)

    try:
        while True:
            for f in sorted(inbox.glob("*.json")):
                marker = _read_marker(f)
                if marker.exists():
                    continue
                try:
                    msg = json.loads(f.read_text())
                except (json.JSONDecodeError, OSError):
                    continue

                callback(msg, f)
                marker.touch()

                if msg.get("type") == "shutdown":
                    return

            time.sleep(interval)
    except KeyboardInterrupt:
        pass


def drop_result(
    agent_name: str,
    task_id: str,
    content: str,
    fmt: str = "md",
) -> Path:
    """Write a completed work result to outbox/.

    Args:
        agent_name: Who completed the work.
        task_id: The task identifier.
        content: The result content (markdown or JSON string).
        fmt: File extension — "md" or "json".

    Returns:
        Path to the written file.
    """
    OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    ext = fmt if fmt in ("md", "json") else "md"
    dest = OUTBOX_DIR / f"{task_id}_{agent_name}.{ext}"

    if ext == "json":
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            data = {"result": content}
        _atomic_write_json(dest, data)
    else:
        _atomic_write_text(dest, content)

    log_activity(agent_name, "result_dropped", f"Result for task {task_id} by {agent_name}")
    return dest


def collect_results(task_id: Optional[str] = None) -> list[dict]:
    """Read all results from outbox/, optionally filtered by task_id.

    Returns a list of dicts with keys: task_id, agent, format, path, content.
    """
    if not OUTBOX_DIR.exists():
        return []

    results = []
    for f in sorted(OUTBOX_DIR.iterdir()):
        if f.name.startswith(".") or f.suffix not in (".md", ".json"):
            continue
        # Parse filename: {task_id}_{agent_name}.{ext}
        stem = f.stem  # e.g. "42_gemini"
        parts = stem.split("_", 1)
        if len(parts) != 2:
            continue
        file_task_id, agent = parts

        if task_id is not None and file_task_id != task_id:
            continue

        try:
            content = f.read_text()
        except OSError:
            continue

        entry = {
            "task_id": file_task_id,
            "agent": agent,
            "format": f.suffix.lstrip("."),
            "path": str(f),
            "content": content,
        }
        # Parse JSON content if applicable
        if f.suffix == ".json":
            try:
                entry["data"] = json.loads(content)
            except json.JSONDecodeError:
                pass

        results.append(entry)

    return results


# ── CLI ──────────────────────────────────────────────────────────


def _cli_send(args: argparse.Namespace) -> None:
    meta = {}
    if args.metadata:
        try:
            meta = json.loads(args.metadata)
        except json.JSONDecodeError:
            print("ERROR: --metadata must be valid JSON", file=sys.stderr)
            sys.exit(1)

    path = send_message(
        from_agent=args.sender,
        to_agent=args.to,
        msg_type=args.type,
        subject=args.subject,
        body=args.body,
        metadata=meta,
    )
    print(f"Sent -> {path}")


def _cli_read(args: argparse.Namespace) -> None:
    messages = read_inbox(args.agent, unread_only=not args.all)
    if not messages:
        label = "No messages" if args.all else "No unread messages"
        print(f"[{args.agent}] {label}.")
        return
    for i, msg in enumerate(messages, 1):
        subject = msg.get("subject", "(no subject)")
        sender = msg.get("from", "?")
        mtype = msg.get("type", "?")
        ts = msg.get("timestamp", "?")
        body = msg.get("body", "")
        print(f"--- Message {i} [{mtype}] from {sender} at {ts} ---")
        print(f"Subject: {subject}")
        if body:
            print(body)
        print()


def _cli_watch(args: argparse.Namespace) -> None:
    def _on_message(msg: dict, path: Path) -> None:
        ts = msg.get("timestamp", "?")
        sender = msg.get("from", "?")
        mtype = msg.get("type", "?")
        subject = msg.get("subject", "")
        body = msg.get("body", "")
        header = f"[{ts}] {sender} ({mtype})"
        if subject:
            header += f": {subject}"
        print(header)
        if body:
            print(f"  {body}")

    print(f"Watching inbox for '{args.agent}' (Ctrl-C to stop)...")
    watch_inbox(args.agent, _on_message, interval=args.interval)


def _cli_drop(args: argparse.Namespace) -> None:
    content = args.content
    if content == "-":
        content = sys.stdin.read()

    path = drop_result(
        agent_name=args.agent,
        task_id=args.task_id,
        content=content,
        fmt=args.format,
    )
    print(f"Result -> {path}")


def _cli_collect(args: argparse.Namespace) -> None:
    results = collect_results(task_id=args.task_id)
    if not results:
        label = f"task {args.task_id}" if args.task_id else "any task"
        print(f"No results found for {label}.")
        return
    for r in results:
        print(f"--- [{r['task_id']}] {r['agent']} ({r['format']}) ---")
        print(r["content"])
        print()


def _cli_clear(args: argparse.Namespace) -> None:
    count = clear_inbox(args.agent)
    print(f"Cleared {count} message(s) from [{args.agent}] inbox.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="message_bus",
        description="ALLSTAR PROTOCOL — File-Based Message Bus",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # send
    p_send = sub.add_parser("send", help="Send a message to an agent")
    p_send.add_argument("--from", dest="sender", required=True, help="Sender agent name")
    p_send.add_argument("--to", required=True, help="Recipient agent name")
    p_send.add_argument("--type", default="task", choices=sorted(MESSAGE_TYPES), help="Message type")
    p_send.add_argument("--subject", required=True, help="Message subject line")
    p_send.add_argument("--body", default="", help="Message body text")
    p_send.add_argument("--metadata", default=None, help="JSON string of extra metadata")
    p_send.set_defaults(func=_cli_send)

    # read
    p_read = sub.add_parser("read", help="Read an agent's inbox")
    p_read.add_argument("--agent", required=True, help="Agent name")
    p_read.add_argument("--all", action="store_true", help="Show all messages (including already read)")
    p_read.set_defaults(func=_cli_read)

    # watch
    p_watch = sub.add_parser("watch", help="Watch an agent's inbox for new messages")
    p_watch.add_argument("--agent", required=True, help="Agent name")
    p_watch.add_argument("--interval", type=float, default=WATCH_POLL_INTERVAL, help="Poll interval in seconds")
    p_watch.set_defaults(func=_cli_watch)

    # drop
    p_drop = sub.add_parser("drop", help="Drop a result into outbox")
    p_drop.add_argument("--agent", required=True, help="Agent who completed the work")
    p_drop.add_argument("--task-id", required=True, help="Task identifier")
    p_drop.add_argument("--content", required=True, help="Result content (use '-' for stdin)")
    p_drop.add_argument("--format", default="md", choices=["md", "json"], help="Output format")
    p_drop.set_defaults(func=_cli_drop)

    # collect
    p_collect = sub.add_parser("collect", help="Collect results from outbox")
    p_collect.add_argument("--task-id", default=None, help="Filter by task ID")
    p_collect.set_defaults(func=_cli_collect)

    # clear
    p_clear = sub.add_parser("clear", help="Clear an agent's inbox")
    p_clear.add_argument("--agent", required=True, help="Agent name")
    p_clear.set_defaults(func=_cli_clear)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
