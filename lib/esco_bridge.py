#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — ESCO Voice-to-Inbox Bridge

Polls VOXXXTEND's STT history for new transcriptions and forwards
them to claude-lead's inbox as messages. This allows voice commands
spoken into ESCO to reach Claude Code as actionable inbox messages.

Can run standalone or be imported by dashboard_server.py.

Usage (standalone):
    python3 esco_bridge.py              # run polling loop
    python3 esco_bridge.py --once       # single check, no loop
    python3 esco_bridge.py --interval 5 # custom poll interval
"""

import argparse
import json
import os
import sys
import urllib.request
import urllib.error
from pathlib import Path

# Add lib/ to path for sibling imports
LIB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB_DIR))

from message_bus import send_message
from activity_log import log_activity

VOXXXTEND_STT_URL = os.environ.get(
    "VOXXXTEND_STT_URL",
    "http://127.0.0.1:5050/stt/history"
)

PROTOCOL_ROOT = LIB_DIR.parent
STATE_FILE = PROTOCOL_ROOT / ".esco_bridge_state"
DEFAULT_INTERVAL = 3.0  # seconds


def _load_state():
    """Load last-processed transcription count."""
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text())
            return data.get("last_total", 0)
        except (json.JSONDecodeError, OSError):
            pass
    return 0


def _save_state(last_total):
    """Save last-processed transcription count."""
    try:
        STATE_FILE.write_text(json.dumps({"last_total": last_total}))
    except OSError:
        pass


def check_and_forward(last_total=None):
    """Check for new ESCO transcriptions and forward to claude-lead inbox.

    Args:
        last_total: Previous total count (for delta detection).
                    If None, loads from state file.

    Returns:
        (new_total, forwarded_count): Updated total and number of new messages forwarded.
    """
    if last_total is None:
        last_total = _load_state()

    try:
        url = f"{VOXXXTEND_STT_URL}?limit=10"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return last_total, 0

    new_total = data.get("total", 0)
    transcriptions = data.get("transcriptions", [])

    if new_total <= last_total or not transcriptions:
        return new_total, 0

    # Forward only the NEW transcriptions (delta)
    delta = new_total - last_total
    new_items = transcriptions[-delta:] if delta <= len(transcriptions) else transcriptions

    forwarded = 0
    for item in new_items:
        text = item.get("text") or item.get("transcription") or ""
        text = text.strip()
        if not text:
            continue

        # Send to claude-lead inbox
        try:
            send_message(
                from_agent="esco",
                to_agent="claude-lead",
                msg_type="status",
                subject="Voice command",
                body=text,
            )
            log_activity("esco", "voice_forwarded", f"ESCO → claude-lead: {text[:80]}")
            forwarded += 1
        except Exception:
            pass

    _save_state(new_total)
    return new_total, forwarded


def main():
    parser = argparse.ArgumentParser(description="ESCO Voice-to-Inbox Bridge (manual --once only)")
    parser.add_argument("--once", action="store_true", default=True,
                        help="Single check (default, only supported mode)")
    parser.parse_args()

    total, forwarded = check_and_forward()
    if forwarded:
        print(f"Forwarded {forwarded} transcription(s)")
    else:
        print("No new transcriptions")


if __name__ == "__main__":
    main()
