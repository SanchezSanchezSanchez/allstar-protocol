#!/usr/bin/env python3
"""Voice Notifier — automatic voice announcements for ALLSTAR events.

Speaks short, one-sentence announcements so SANCHEZ3X hears every
significant event without watching the screen.

Usage:
    python voice_notifier.py notify <event_type> <detail>
    python voice_notifier.py events                         List event types
    python voice_notifier.py test                            Test announcement

Event types:
    agent_online   — "Gemini is online"
    agent_offline  — "Qwen went offline"
    task_assigned  — "Task 5 assigned to Gemini"
    task_completed — "Victoria completed task 3"
    result_ready   — "New result from Qwen in the outbox"
    error          — "Error: Gemini crashed"
    broadcast      — "Broadcasting to all agents"
"""

import sys
import time
from pathlib import Path

# Resolve paths relative to this file
LIB_DIR = Path(__file__).resolve().parent
PROTOCOL_ROOT = LIB_DIR.parent
RATE_LIMIT_FILE = PROTOCOL_ROOT / ".voice_last_spoke"

# Rate limit: minimum seconds between voice announcements
RATE_LIMIT_SECONDS = 5

# Import voice_router from same directory
sys.path.insert(0, str(LIB_DIR))
import voice_router


# Event type → message template
# {detail} is replaced with the detail string passed to notify()
EVENT_TEMPLATES = {
    "agent_online": "{detail} is online",
    "agent_offline": "{detail} went offline",
    "task_assigned": "Task {detail}",
    "task_completed": "{detail}",
    "result_ready": "New result from {detail} in the outbox",
    "error": "Error: {detail}",
    "broadcast": "Broadcasting: {detail}",
}


def _seconds_since_last_speak() -> float:
    """Return seconds since last voice announcement."""
    if not RATE_LIMIT_FILE.exists():
        return float("inf")
    try:
        last = float(RATE_LIMIT_FILE.read_text().strip())
        return time.time() - last
    except (ValueError, OSError):
        return float("inf")


def _record_speak_time():
    """Record the current time as last speak time."""
    try:
        RATE_LIMIT_FILE.write_text(str(time.time()))
    except OSError:
        pass


def _wait_for_rate_limit():
    """Block until rate limit allows speaking."""
    elapsed = _seconds_since_last_speak()
    if elapsed < RATE_LIMIT_SECONDS:
        wait = RATE_LIMIT_SECONDS - elapsed
        time.sleep(wait)


def format_message(event_type: str, detail: str) -> str | None:
    """Format an event into a spoken message.

    Returns None if event_type is unknown.
    """
    template = EVENT_TEMPLATES.get(event_type)
    if template is None:
        return None
    return template.format(detail=detail)


def notify(event_type: str, detail: str, voice: str = "claude-lead") -> bool:
    """Speak a notification for an event.

    Args:
        event_type: One of the EVENT_TEMPLATES keys
        detail: Context string (agent name, task description, error message)
        voice: Which agent voice to use (default: claude-lead / Star)

    Returns:
        True if spoken successfully
    """
    message = format_message(event_type, detail)
    if message is None:
        print(f"[voice_notifier] Unknown event type: {event_type}", file=sys.stderr)
        print(f"[voice_notifier] Valid types: {', '.join(sorted(EVENT_TEMPLATES.keys()))}", file=sys.stderr)
        return False

    # Rate limiting — wait if we spoke too recently
    _wait_for_rate_limit()

    # Speak via voice router
    ok = voice_router.speak(voice, message)
    if ok:
        _record_speak_time()
        print(f"[voice_notifier] {event_type}: {message}")
    else:
        print(f"[voice_notifier] Failed to speak: {message}", file=sys.stderr)

    return ok


def list_events():
    """Print all supported event types and their templates."""
    print(f"{'Event Type':<18} {'Template'}")
    print("-" * 55)
    for event_type, template in sorted(EVENT_TEMPLATES.items()):
        print(f"{event_type:<18} {template}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "notify":
        if len(sys.argv) < 4:
            print("Usage: voice_notifier.py notify <event_type> <detail>", file=sys.stderr)
            print(f"Event types: {', '.join(sorted(EVENT_TEMPLATES.keys()))}", file=sys.stderr)
            sys.exit(1)
        event_type = sys.argv[2]
        detail = " ".join(sys.argv[3:])
        ok = notify(event_type, detail)
        sys.exit(0 if ok else 1)

    elif cmd == "events":
        list_events()

    elif cmd == "test":
        print("[voice_notifier] Running test announcement...")
        notify("broadcast", "Voice notifier test complete")

    else:
        print(f"Unknown command: {cmd}", file=sys.stderr)
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
