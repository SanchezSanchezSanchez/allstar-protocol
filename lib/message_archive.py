#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Sent Message Archive

Stores copies of outgoing messages in sent/{from_agent}/{timestamp}_{to_agent}.json.
Called by message_bus.send_message() after each successful delivery.
Failure MUST NOT break message delivery — all errors are silently swallowed by caller.
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL_ROOT = Path(__file__).resolve().parent.parent
SENT_DIR = PROTOCOL_ROOT / "sent"


def _now_filename() -> str:
    """Timestamp safe for filenames: 20260314T062300Z"""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON atomically via tempfile + rename (same-filesystem guarantee)."""
    fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp", prefix=".archive_", dir=path.parent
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


def archive_sent(msg: dict) -> Path:
    """Archive a sent message to sent/{from_agent}/{timestamp}_{to_agent}.json.

    Args:
        msg: The message dict as returned by make_message() — must contain
             at least 'from' and 'to' keys.

    Returns:
        Path to the written archive file.
    """
    from_agent = msg.get("from", "unknown")
    to_agent = msg.get("to", "unknown")

    agent_dir = SENT_DIR / from_agent
    agent_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{_now_filename()}_{to_agent}.json"
    dest = agent_dir / filename
    _atomic_write_json(dest, msg)
    return dest


def list_sent(from_agent=None) -> list[dict]:
    """Return archived sent messages, optionally filtered by sender.

    Args:
        from_agent: If provided, only return messages from this agent.

    Returns:
        List of message dicts sorted by filename (timestamp order).
    """
    if not SENT_DIR.exists():
        return []

    messages = []
    if from_agent:
        dirs = [SENT_DIR / from_agent]
    else:
        dirs = [d for d in SENT_DIR.iterdir() if d.is_dir()]

    for agent_dir in dirs:
        if not agent_dir.exists():
            continue
        for f in sorted(agent_dir.glob("*.json")):
            try:
                msg = json.loads(f.read_text())
                msg["_archive_file"] = str(f)
                messages.append(msg)
            except (json.JSONDecodeError, OSError):
                continue

    return messages
