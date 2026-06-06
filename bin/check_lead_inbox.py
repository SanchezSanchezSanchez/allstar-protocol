#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Lead Inbox Checker

Reads unread messages from claude-lead's inbox and formats them
for Claude Code to process. Marks messages as read after display.

Usage:
    python3 check_lead_inbox.py          # unread only
    python3 check_lead_inbox.py --all    # all messages
    python3 check_lead_inbox.py --json   # JSON output for programmatic use
"""

import argparse
import json
import sys
from pathlib import Path

# Add lib/ to path
LIB_DIR = Path(__file__).resolve().parent.parent / "lib"
sys.path.insert(0, str(LIB_DIR))

from message_bus import read_inbox


def main():
    parser = argparse.ArgumentParser(description="Check claude-lead inbox")
    parser.add_argument("--all", action="store_true", help="Show all messages (including read)")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Output as JSON")
    parser.add_argument("--agent", default="claude-lead", help="Agent inbox to check (default: claude-lead)")
    args = parser.parse_args()

    messages = read_inbox(args.agent, unread_only=not args.all)

    if args.json_output:
        # Strip internal _file field for clean output
        clean = []
        for m in messages:
            c = dict(m)
            c.pop("_file", None)
            clean.append(c)
        print(json.dumps(clean, indent=2))
        return

    if not messages:
        label = "No messages" if args.all else "No unread messages"
        print(f"[{args.agent}] {label}.")
        return

    print(f"[{args.agent}] {len(messages)} message(s):\n")

    for i, msg in enumerate(messages, 1):
        sender = msg.get("from", "?")
        mtype = msg.get("type", "?")
        subject = msg.get("subject", "(no subject)")
        body = msg.get("body", "")
        ts = msg.get("timestamp", "?")[:19]

        print(f"  [{i}] {mtype.upper()} from {sender} at {ts}")
        print(f"      Subject: {subject}")
        if body and body != subject:
            # Indent body lines
            for line in body.split("\n")[:10]:
                print(f"      {line}")
            if body.count("\n") > 10:
                print(f"      ... ({body.count(chr(10)) - 10} more lines)")
        print()


if __name__ == "__main__":
    main()
