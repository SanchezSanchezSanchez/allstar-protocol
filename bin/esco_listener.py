#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — ESCO Listener (Direct Brain)

Watches inbox/esco/ for text messages, calls CompanionBrain.think() directly,
posts responses to dashboard Transmissions, speaks via Snoop voice.

Coexists with companion loop (voice/STT). Both share /tmp/esco_brain.lock
to prevent simultaneous brain.think() calls (GPU model contention).

MUST run under VOXXXTEND venv Python: venv/bin/python

Usage:
    python3 esco_listener.py           # foreground
    python3 esco_listener.py --daemon  # background with PID file
"""

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

# VOXXXTEND imports — requires venv with mlx
VOXXXTEND_ROOT = Path(os.environ.get(
    "VOXXXTEND_ROOT",
    str(Path.home() / "CODE/05_DEPLOYING/VOXXXTEND")
))
sys.path.insert(0, str(VOXXXTEND_ROOT))

# ALLSTAR imports
ALLSTAR_ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = ALLSTAR_ROOT / "lib"
sys.path.insert(0, str(LIB_DIR))

from message_bus import read_inbox
from activity_log import log_activity

DASHBOARD_URL = os.environ.get("ALLSTAR_DASHBOARD_URL", "http://localhost:7777")
PID_FILE = ALLSTAR_ROOT / ".pids" / "listener_esco.pid"
BRAIN_LOCK_PATH = "/tmp/esco_brain.lock"
VOICE_LOCK_PATH = str(ALLSTAR_ROOT / ".pids" / ".voice_lock")
SPEAK_SCRIPT = str(VOXXXTEND_ROOT / "bin" / "speak_companion.sh")
POLL_INTERVAL = 2.0

_running = True
_brain = None


# ── Brain Management ─────────────────────────────────────

def _load_brain():
    """Load CompanionBrain (one-time, ~10s for model load)."""
    global _brain
    if _brain is not None:
        return _brain

    print("[ESCO] Loading CompanionBrain...")
    from core.companion_brain import CompanionBrain

    _brain = CompanionBrain(routing_mode="single")
    result = _brain.load()
    if _brain.loaded:
        print(f"[ESCO] Brain loaded: {_brain._model_path}")
    else:
        print(f"[ESCO] Brain load FAILED: {result}")
        _brain = None
    return _brain


def _think_with_lock(user_input, context=""):
    """Call brain.think() with cross-process file lock."""
    brain = _load_brain()
    if brain is None:
        return None

    fd = os.open(BRAIN_LOCK_PATH, os.O_WRONLY | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return brain.think(user_input, context=context)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ── Dashboard API ────────────────────────────────────────

def _api_post(path, data):
    """POST JSON to dashboard API."""
    try:
        body = json.dumps(data).encode()
        req = urllib.request.Request(
            f"{DASHBOARD_URL}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status == 200
    except Exception as e:
        print(f"[WARN] API call to {path} failed: {e}", flush=True)
        return False


def _dashboard_send(from_agent, to_agent, subject, body_text):
    """Send message to dashboard Transmissions."""
    _api_post("/api/send", {
        "from": from_agent,
        "to": to_agent,
        "type": "chat",
        "subject": subject,
        "body": body_text,
    })


# ── Voice (Snoop) ────────────────────────────────────────

def _speak(message):
    """Speak via Snoop voice with cross-process voice lock."""
    if not message or not os.path.exists(SPEAK_SCRIPT):
        return
    lock_dir = os.path.dirname(VOICE_LOCK_PATH)
    os.makedirs(lock_dir, exist_ok=True)
    try:
        fd = os.open(VOICE_LOCK_PATH, os.O_WRONLY | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            env = {**os.environ, "VOXXXTEND_PLAYBACK_BACKEND": "afplay", "VOXXXTEND_VOICE_LOCK": VOICE_LOCK_PATH}
            subprocess.run(
                [SPEAK_SCRIPT, "--direct", message[:200]],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                env=env,
            )
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    except Exception:
        pass


# ── Conversation History ─────────────────────────────────

def _build_esco_context(limit=15):
    """Build conversation history from ESCO's inbox + sent dirs."""
    all_msgs = []
    for subdir, direction in [("inbox/esco", "received"), ("sent/esco", "sent")]:
        root = ALLSTAR_ROOT / subdir
        if not root.exists():
            continue
        recent_files = sorted(root.glob("*.json"))[-limit:]
        for f in recent_files:
            try:
                msg = json.loads(f.read_text())
                msg["_dir"] = direction
                all_msgs.append(msg)
            except (json.JSONDecodeError, OSError):
                continue

    all_msgs.sort(key=lambda m: m.get("timestamp", ""))
    recent = all_msgs[-limit:]

    if not recent:
        return ""

    lines = []
    for m in recent:
        who = m.get("from", "?")
        body = (m.get("body") or m.get("subject", ""))[:200]
        ts = m.get("timestamp", "")[:19]
        lines.append(f"[{ts}] {who}: {body}")
    return "\n".join(lines)


# ── Agent Command Parsing ─────────────────────────────────

def _parse_agent_commands(response):
    """Parse @agent: message commands from ESCO response."""
    commands = []
    clean_lines = []

    for line in response.split("\n"):
        match = re.match(r"@(\S+?):\s*(.+)", line.strip())
        if match:
            target = match.group(1).strip()
            message = match.group(2).strip()
            commands.append((target, message))
        else:
            clean_lines.append(line)

    return "\n".join(clean_lines).strip(), commands


# ── Message Handler ───────────────────────────────────────

def handle_message(msg):
    """Process one inbox message: build context, call brain, respond."""
    sender = msg.get("from", "unknown")
    body = (msg.get("body") or msg.get("subject", "")).strip()
    subject = msg.get("subject", body[:40])

    if not body:
        return

    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] Message from {sender}: {body[:80]}")

    # Build conversation context
    history = _build_esco_context()

    # Enrich input with history
    if history:
        enriched = f"[CONVERSATION HISTORY]\n{history}\n\n[NEW MESSAGE from {sender}]\n{body}"
    else:
        enriched = f"[MESSAGE from {sender}]\n{body}"

    # Call brain with file lock (coexists with companion loop)
    print(f"  [{time.strftime('%H:%M:%S')}] Calling brain.think()...")
    decision = _think_with_lock(enriched)

    if decision is None:
        _dashboard_send("esco", sender, f"RE: {subject}", "[ESCO brain not loaded]")
        return

    # Extract response
    action = decision.action if hasattr(decision, 'action') else "respond"
    response = decision.message if hasattr(decision, 'message') else str(decision)

    if action == "ignore" or not response:
        print(f"  [{time.strftime('%H:%M:%S')}] Brain chose to ignore")
        return

    # Parse agent forwarding commands
    clean_response, agent_commands = _parse_agent_commands(response)
    if not clean_response and agent_commands:
        targets = ", ".join(t for t, _ in agent_commands)
        clean_response = f"Sent message to {targets}."

    ts2 = time.strftime("%H:%M:%S")
    print(f"  [{ts2}] Response ({len(clean_response)} chars): {clean_response[:100]}")

    # Post to dashboard Transmissions
    _dashboard_send("esco", sender, f"RE: {subject}", clean_response)

    # Forward agent commands
    for target, target_msg in agent_commands:
        print(f"  [FORWARD] esco → {target}: {target_msg[:60]}")
        _dashboard_send("esco", target, "From ESCO", target_msg)
        log_activity("esco", "agent_forward", f"esco → {target}: {target_msg[:80]}")

    # Speak via Snoop voice — strip markdown so TTS doesn't say "asterisk"
    speak_text = clean_response[:150] if len(clean_response) < 150 else clean_response[:147] + "..."
    speak_text = re.sub(r'\*{1,3}', '', speak_text)
    speak_text = re.sub(r'#{1,6}\s*', '', speak_text)
    speak_text = re.sub(r'`{1,3}[^`]*`{1,3}', '', speak_text)
    speak_text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', speak_text)
    speak_text = re.sub(r'[_~]{1,2}', '', speak_text)
    speak_text = speak_text.replace('🎤', '').replace('🔥', '').replace('💪', '').strip()
    _speak(speak_text)

    log_activity("esco", "ai_response", f"Responded to {sender}: {clean_response[:80]}")


# ── Main Loop ─────────────────────────────────────────────

def listen():
    """Watch inbox/esco/ and respond to messages."""
    global _running

    # Create inbox dir
    inbox_dir = ALLSTAR_ROOT / "inbox" / "esco"
    inbox_dir.mkdir(parents=True, exist_ok=True)

    # Pre-load brain
    _load_brain()

    print(f"[ESCO LISTENER] Brain: direct import (with file lock)")
    print(f"[ESCO LISTENER] Voice: Snoop (speak_companion.sh)")
    print(f"[ESCO LISTENER] Inbox: inbox/esco/ (poll every {POLL_INTERVAL}s)")
    print(f"[ESCO LISTENER] Dashboard: {DASHBOARD_URL}")
    print(f"[ESCO LISTENER] Ctrl-C to stop\n")

    log_activity("esco", "listener_started", "ESCO listener online (direct brain)")
    _api_post(f"/agents/esco/update", {"status": "online"})

    while _running:
        try:
            messages = read_inbox("esco", unread_only=True)
            for msg in messages:
                try:
                    handle_message(msg)
                except Exception as e:
                    print(f"[ERROR] {e}")
                    sender = msg.get("from", "unknown")
                    _dashboard_send("esco", sender, "Error", f"ESCO error: {e}")
        except Exception as e:
            print(f"[ERROR] Inbox read failed: {e}")

        time.sleep(POLL_INTERVAL)

    _api_post(f"/agents/esco/update", {"status": "offline"})
    log_activity("esco", "listener_stopped", "ESCO listener offline")
    print("\n[ESCO LISTENER] Stopped.")


def _signal_handler(sig, frame):
    global _running
    _running = False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ESCO Listener (Direct Brain)")
    parser.add_argument("--daemon", action="store_true")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    if args.daemon:
        PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        PID_FILE.write_text(str(os.getpid()))
        try:
            listen()
        finally:
            try:
                PID_FILE.unlink()
            except OSError:
                pass
    else:
        listen()


if __name__ == "__main__":
    main()
