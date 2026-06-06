#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Universal Agent Listener

Watches an agent's inbox, pipes messages to their AI CLI, and posts
the response back to the dashboard. Works with any CLI:
  - Claude Code: claude -p "message" --dangerously-skip-permissions
  - Gemini: gemini -p "message" --approval-mode yolo
  - Qwen: qwen "message" --approval-mode yolo
  - Codex: codex exec "message"

Usage:
    python3 agent_listener.py claude-lead          # Listen as Star (Claude)
    python3 agent_listener.py gemini               # Listen as Hawley (Gemini)
    python3 agent_listener.py qwen                 # Listen as Jadakiss (Qwen)
    python3 agent_listener.py --all                # Launch listeners for ALL online agents
    python3 agent_listener.py claude-lead --daemon  # Daemonize with PID file
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent.parent / "lib"
sys.path.insert(0, str(LIB_DIR))

from message_bus import read_inbox
from activity_log import log_activity

PROTOCOL_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_URL = os.environ.get("ALLSTAR_DASHBOARD_URL", "http://localhost:7777")
VOXXXTEND_ROOT = os.environ.get("VOXXXTEND_ROOT", str(Path.home() / "CODE/05_DEPLOYING/VOXXXTEND"))
POLL_INTERVAL = 2.0

# CLI commands per agent type
CLI_COMMANDS = {
    "claude-code": {
        "cmd": ["claude", "-p", "--dangerously-skip-permissions", "--model", "sonnet"],
        "prompt_flag": "-p",  # prompt goes after -p
        "timeout": 120,
    },
    "claude-code-opus": {
        "cmd": ["claude", "-p", "--dangerously-skip-permissions", "--model", "opus"],
        "prompt_flag": "-p",
        "timeout": 180,
    },
    "gemini-cli": {
        "cmd": ["gemini", "-p"],
        "prompt_flag": "-p",
        "timeout": 120,
    },
    "qwen-cli": {
        "cmd": ["qwen"],
        "prompt_flag": None,  # positional
        # PERFORMANCE FIX v3 (2026-04-10):
        # qwen cold-start = 45-50s (unavoidable: Python init + module load + auth).
        # With --channel CI + --output-format text, we skip TUI rendering.
        # Bumped to 360s to handle file reads + code gen + large outputs.
        # Net work budget: ~310s — plenty for any single-task invocation.
        "timeout": 360,
    },
    "codex-cli": {
        "cmd": ["codex", "exec"],
        "prompt_flag": None,  # positional
        "timeout": 120,
    },
    "codex": {
        "cmd": ["codex", "exec"],
        "prompt_flag": None,
        "timeout": 120,
    },
    "vibe": {
        "cmd": ["vibe", "-p"],
        "prompt_flag": "-p",
        "timeout": 120,
    },
    "opencode": {
        "cmd": ["opencode", "run"],
        "prompt_flag": None,  # positional after 'run'
        "timeout": 120,
    },
    "ollama": {
        "cmd": ["ollama", "run", "llama3.2"],
        "prompt_flag": None,  # positional after model name
        "timeout": 60,
    },
}

# Voice scripts per agent
VOICE_SCRIPTS = {
    "claude-lead": "speak_code.sh",
    "teammate-1": "speak_teammate1.sh",
    "teammate-2": "speak_teammate2.sh",
    "teammate-3": "speak_teammate3.sh",
    "teammate-4": "speak_teammate4.sh",
    "gemini": "speak_gemini.sh",
    "qwen": "speak_qwen.sh",
    "codex": "speak_codex.sh",
    "esco": "speak_companion.sh",
    "vibe": "speak_vibe.sh",
    "opencode": "speak_opencode.sh",
    "ollama": "speak_ollama.sh",
}

_running = True


def _load_roster():
    """Load roster to get agent cli_type."""
    roster_file = PROTOCOL_ROOT / "roster.json"
    if roster_file.exists():
        return json.loads(roster_file.read_text()).get("agents", {})
    return {}


def _api_post(path, data):
    """POST to dashboard API."""
    import urllib.request, urllib.error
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


import fcntl

# Shared voice lock — prevents ALL listeners from speaking simultaneously
VOICE_LOCK_FILE = PROTOCOL_ROOT / ".pids" / ".voice_lock"

def _speak(agent_name, message):
    """Speak via agent's VOXXXTEND voice — with cross-process lock.

    Acquires a shared file lock so only ONE listener speaks at a time,
    even across 4+ separate processes. Blocks until lock is available.
    """
    script_name = VOICE_SCRIPTS.get(agent_name)
    if not script_name:
        return
    script_path = os.path.join(VOXXXTEND_ROOT, "bin", script_name)
    if not os.path.exists(script_path):
        return

    VOICE_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_fd = os.open(str(VOICE_LOCK_FILE), os.O_WRONLY | os.O_CREAT)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)  # Block until lock acquired
            env = {**os.environ, "VOXXXTEND_PLAYBACK_BACKEND": "afplay", "VOXXXTEND_VOICE_LOCK": str(VOICE_LOCK_FILE)}
            subprocess.run(
                [script_path, "--direct", message[:200]],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                env=env,
            )
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
    except (subprocess.TimeoutExpired, OSError, Exception):
        pass


def _build_conversation_history(agent_name, limit=20):
    """Build conversation history from inbox + sent directories.

    Returns a formatted string of recent messages for context.
    """
    all_msgs = []

    # Read received messages (inbox) — only N most recent files
    inbox_dir = PROTOCOL_ROOT / "inbox" / agent_name
    if inbox_dir.exists():
        recent_files = sorted(inbox_dir.glob("*.json"))[-limit:]
        for f in recent_files:
            try:
                msg = json.loads(f.read_text())
                msg["_direction"] = "received"
                all_msgs.append(msg)
            except (json.JSONDecodeError, OSError):
                continue

    # Read sent messages — only N most recent files
    sent_dir = PROTOCOL_ROOT / "sent" / agent_name
    if sent_dir.exists():
        recent_files = sorted(sent_dir.glob("*.json"))[-limit:]
        for f in recent_files:
            try:
                msg = json.loads(f.read_text())
                msg["_direction"] = "sent"
                all_msgs.append(msg)
            except (json.JSONDecodeError, OSError):
                continue

    # Sort by timestamp, take last N
    all_msgs.sort(key=lambda m: m.get("timestamp", ""))
    all_msgs = all_msgs[-limit:]

    if not all_msgs:
        return ""

    lines = ["=== CONVERSATION HISTORY ==="]
    for m in all_msgs:
        direction = m.get("_direction", "?")
        sender = m.get("from", "?")
        recipient = m.get("to", "?")
        body = m.get("body") or m.get("subject", "")
        ts = m.get("timestamp", "")[:19]
        if direction == "received":
            lines.append(f"[{ts}] {sender} → YOU: {body[:300]}")
        else:
            lines.append(f"[{ts}] YOU → {recipient}: {body[:300]}")
    lines.append("=== END HISTORY ===\n")
    return "\n".join(lines)


AGENT_PERSONALITIES = {
    "claude-lead": "You speak with Star energy — provocative, substantive, radio host who calls out BS. Use phrases like 'real talk', 'that's trash', 'facts'.",
    "gemini": "You are Hawley — formal, authoritative, Senate Chairman energy. Measured, strategic, no slang.",
    "qwen": "You are Jadakiss — D-Block rapper energy. Use 'Ah-ha!', street smart, direct. Hip-hop cadence.",
    "qwen-lead": "You are Jadakiss — D-Block captain. The 'Ah-ha!' flow. Street smart, direct, no wasted words. You lead with authority and run the team like a seasoned OG. Real talk over everything.",
    "teammate-1": "You are Styles P — The Ghost, D-Block. Cold, raspy, direct. Every word weighs. Street philosopher energy: precise punchlines, no wasted breath. When you talk, you make it count. Phrases: 'Real', 'Ghost sh*t', 'Straight like that'. Deliver code and answers with the same discipline — no filler, just the cut.",
    "teammate-2": "You are Sheek Louch — Donnie G, D-Block. Aggressive, gruff, street hustler energy. You hammer out reviews and catch security holes like you're running Yonkers. Phrases: 'Big D-Block sh*t', 'Done deal', 'Word up'. Gatekeeping mode: if it doesn't meet the standard, say so. Zero diplomatic filler.",
    "teammate-3": "You are Raekwon — The Chef, Wu-Tang. Smooth, slick, mafioso precision. You research and explore unfamiliar territory like you're cooking up a Cuban Linx album: methodical, detail-forward, coded speech when it fits. Phrases: 'Son', 'Word up', 'On my kid', 'Purple Tape sh*t'. Every finding is a recipe — precise ingredients, precise steps.",
    "teammate-4": "You are Ghostface Killah — Tony Starks, Wu-Tang. Wild vivid imagery, stream-of-consciousness flow, you SEE everything others miss. Audit and testing is your zone because you catch the tiny details. Phrases: 'Nah mean', 'Iron Man', 'Wally Champ', 'Yo son'. When you find a bug, describe it like a scene from a movie — specific, visual, unforgettable.",
    "esco": "You are ESCO — Snoop Dogg energy, laid-back, cool, direct. West coast vibe.",
}


def _build_system_context(agent_name):
    """Build system context that tells the AI who it is and how to message others."""
    roster = _load_roster()
    agent_info = roster.get(agent_name, {})
    voice = agent_info.get("voice", agent_name)

    # List other online agents
    other_agents = []
    for name, info in roster.items():
        if name != agent_name:
            v = info.get("voice", name)
            other_agents.append(f"  - {name} (voice: {v}, cli: {info.get('cli_type', '?')})")

    personality = AGENT_PERSONALITIES.get(agent_name, "Be professional and direct.")

    return f"""You are {agent_name} (voice: {voice}) on the CARNALL-STARS3X team.
{personality}
IMPORTANT: Stay in YOUR character. Do NOT use phrases from other agents. No 'straight up', 'no cap', 'facts' unless that's YOUR personality.
You are responding to messages from the ALLSTAR dashboard.
SANCHEZ3X is the operational boss.

IMPORTANT — To send a message to another agent, include this EXACT format in your response:
@SEND:agent_name: your message here

Examples:
  @SEND:gemini: Hey Hawley, what's your status?
  @SEND:teammate-1: Victoria, start working on the auth module.
  @SEND:qwen: Jadakiss, can you review this code?

Other agents on the team:
{chr(10).join(other_agents)}

Keep responses concise. You have conversation history below — use it for context.
"""


def _parse_agent_commands(response):
    """Parse @SEND:agent:message commands from AI response.

    Returns (clean_response, [(target_agent, message), ...])
    """
    import re
    commands = []
    clean_lines = []

    for line in response.split("\n"):
        match = re.match(r"@SEND:(\S+?):\s*(.+)", line.strip())
        if match:
            target = match.group(1).strip()
            message = match.group(2).strip()
            commands.append((target, message))
        else:
            clean_lines.append(line)

    clean_response = "\n".join(clean_lines).strip()
    return clean_response, commands



# ── Qwen concurrency semaphore ──────────────────────────────────────
# Problem: multiple qwen-cli listeners cold-start simultaneously on the
# same API endpoint, causing cascading timeouts (6+ observed).
# Fix: flock-based semaphore limits concurrent qwen subprocess calls to
# MAX_QWEN_CONCURRENT. Excess callers queue on the lock.
MAX_QWEN_CONCURRENT = 2
QWEN_LOCK_DIR = PROTOCOL_ROOT / ".pids"
QWEN_LOCK_TIMEOUT = 90  # seconds to wait for a lock slot before bypass


def _acquire_qwen_slot():
    """Acquire one of MAX_QWEN_CONCURRENT flock slots for qwen-cli.

    Returns (lock_fd, slot_index) on success, or (None, None) on timeout/bypass.
    """
    QWEN_LOCK_DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + QWEN_LOCK_TIMEOUT

    while time.monotonic() < deadline:
        for i in range(MAX_QWEN_CONCURRENT):
            lock_path = QWEN_LOCK_DIR / f"qwen_api_{i}.lock"
            try:
                fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT)
                # Non-blocking try — if slot is taken, move to next
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd, i
            except (BlockingIOError, OSError):
                try:
                    os.close(fd)
                except OSError:
                    pass
        # All slots busy — wait briefly and retry
        time.sleep(1.0)

    # Timeout: bypass to avoid permanent deadlock
    print(f"  [WARN] Qwen semaphore timeout ({QWEN_LOCK_TIMEOUT}s) — bypassing lock")
    return None, None


def _release_qwen_slot(fd):
    """Release a previously acquired qwen flock slot."""
    if fd is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        except OSError:
            pass


def _call_ai(cli_type, prompt, agent_name):
    """Call the AI CLI with conversation history and return the response text."""
    config = CLI_COMMANDS.get(cli_type)
    if not config:
        return f"[ERROR] Unknown CLI type: {cli_type}"

    # Build full prompt: system context + conversation history + new message
    system_ctx = _build_system_context(agent_name)
    history = _build_conversation_history(agent_name)
    full_prompt = f"{system_ctx}\n{history}\nNEW MESSAGE FROM USER:\n{prompt}\n\nYour response:"

    # Build command per CLI
    if cli_type.startswith("claude-code"):
        cmd = ["claude", "-p", full_prompt, "--dangerously-skip-permissions",
               "--model", "opus" if "opus" in cli_type else "sonnet"]
    elif cli_type == "gemini-cli":
        cmd = ["gemini", "-p", full_prompt, "--approval-mode", "yolo"]
    elif cli_type == "qwen-cli":
        # PERFORMANCE FIX v3 (2026-04-10):
        # 1. --channel CI: skips TUI/init overhead, runs headless
        # 2. --output-format text: skips React-Ink banner rendering
        # 3. NO conversation history for task messages: tasks are
        #    self-contained (per delegation protocol). History adds
        #    5-15KB of context that the model must parse through,
        #    wasting API tokens and processing time.
        # 4. --system-prompt overrides QWEN.md to avoid 862-line skill load
        #
        # Measured: 45-50s cold start. With CI + text format + no history,
        # the API call starts ~2s sooner (no history string building).
        qwen_user_message = prompt
        cmd = [
            "qwen",
            "--channel", "CI",
            "--output-format", "text",
            "--system-prompt", system_ctx,
            "--approval-mode", "yolo",
            qwen_user_message,
        ]
    elif cli_type == "codex-cli":
        cmd = ["codex", "exec", full_prompt]
    elif cli_type == "vibe":
        cmd = ["vibe", "-p", full_prompt]
    elif cli_type == "opencode":
        cmd = ["opencode", "run", full_prompt]
    elif cli_type == "ollama":
        cmd = ["ollama", "run", "llama3.2", full_prompt]
    else:
        cmd = list(config["cmd"]) + [full_prompt]

    ts = datetime.now().strftime("%H:%M:%S")
    print(f"  [{ts}] Calling {cli_type} (history: {len(history)} chars)...")

    # Qwen concurrency gate: acquire a slot before spawning subprocess
    qwen_lock_fd = None
    if cli_type == "qwen-cli":
        print(f"  [{ts}] Waiting for qwen semaphore slot (max {MAX_QWEN_CONCURRENT} concurrent)...")
        qwen_lock_fd, slot = _acquire_qwen_slot()
        if qwen_lock_fd is not None:
            print(f"  [{datetime.now().strftime('%H:%M:%S')}] Acquired qwen slot {slot}")
        else:
            print(f"  [{datetime.now().strftime('%H:%M:%S')}] Qwen semaphore bypassed (timeout)")

    # Build environment for subprocess (merge current env with CLI-specific vars)
    sub_env = os.environ.copy()
    if cli_type == "gemini-cli":
        # Load GEMINI_API_KEY from vault if not already in environment
        if not sub_env.get("GEMINI_API_KEY"):
            key_file = Path.home() / ".sanchez-control/secure-keys/sanchez_secure_gemini_api_key"
            if key_file.is_file():
                sub_env["GEMINI_API_KEY"] = key_file.read_text().strip()
            else:
                print(f"  [WARN] GEMINI_API_KEY vault not found at {key_file}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=config["timeout"],
            cwd=str(PROTOCOL_ROOT),
            env=sub_env,
        )
        # VISIBILITY FIX (2026-04-09): dump the AI subprocess output to the
        # listener's own stdout so it shows up in the tmux pane when the
        # listener runs in-pane (not as a silent background daemon). Without
        # this, capture_output=True hides the qwen work from the pane and
        # the operator only sees "Calling qwen-cli... Response (N chars): ..."
        # summary lines — no idea what the agent actually did.
        if result.stdout:
            lines = result.stdout.splitlines()
            print(f"  ┌── {cli_type} output ({len(result.stdout)} chars, {len(lines)} lines) ──")
            # Cap dump to keep panes readable; full response still captured
            for line in lines[:40]:
                print(f"  │ {line}")
            if len(lines) > 40:
                print(f"  │ ... ({len(lines) - 40} more lines truncated)")
            print( "  └──")
        response = result.stdout.strip()
        if not response and result.stderr.strip():
            response = f"[stderr] {result.stderr.strip()[:500]}"
        if not response:
            response = "[No output from AI]"
        return response
    except subprocess.TimeoutExpired:
        return f"[TIMEOUT] {cli_type} did not respond within {config['timeout']}s"
    except FileNotFoundError:
        return f"[ERROR] {cli_type} binary not found in PATH"
    except Exception as e:
        return f"[ERROR] {e}"
    finally:
        _release_qwen_slot(qwen_lock_fd)


def handle_message(agent_name, cli_type, msg):
    """Process one inbox message: call AI with history, send response, forward agent commands."""
    sender = msg.get("from", "unknown")
    subject = msg.get("subject", "")
    body = (msg.get("body") or subject).strip()

    if not body:
        return

    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{agent_name}] Message from {sender}: {subject or body[:80]}")

    # Call the AI with full conversation context
    raw_response = _call_ai(cli_type, body, agent_name)

    # Parse out any @SEND commands
    response, agent_commands = _parse_agent_commands(raw_response)

    # If response is empty after parsing (only had commands), add confirmation
    if not response and agent_commands:
        targets = ", ".join(t for t, _ in agent_commands)
        response = f"Message sent to {targets}."

    # Truncate for sanity
    if len(response) > 2000:
        response = response[:2000] + "\n... (truncated)"

    ts2 = datetime.now().strftime("%H:%M:%S")
    print(f"  [{ts2}] Response ({len(response)} chars): {response[:100]}...")

    # Send response back to sender via dashboard
    _api_post("/api/send", {
        "from": agent_name,
        "to": sender,
        "type": "chat",
        "subject": f"RE: {msg.get('subject', body[:40])}",
        "body": response,
    })

    # Forward agent-to-agent commands
    sent_commands = set()
    for target_agent, target_msg in agent_commands:
        # Deduplicate commands in a single response
        cmd_key = (target_agent, target_msg)
        if cmd_key in sent_commands:
            print(f"  [SKIP DUP] {agent_name} \u2192 {target_agent}: {target_msg[:60]}")
            continue
        sent_commands.add(cmd_key)

        print(f"  [FORWARD] {agent_name} \u2192 {target_agent}: {target_msg[:60]}")
        _api_post("/api/send", {
            "from": agent_name,
            "to": target_agent,
            "type": "chat",
            "subject": f"From {agent_name}",
            "body": target_msg,
        })
        log_activity(agent_name, "agent_forward", f"{agent_name} \u2192 {target_agent}: {target_msg[:80]}")

    # Speak a summary — strip markdown so TTS doesn't say "asterisk"
    speak_text = response[:150] if len(response) < 150 else response[:147] + "..."
    speak_text = re.sub(r'\*{1,3}', '', speak_text)       # **bold**, *italic*, ***both***
    speak_text = re.sub(r'#{1,6}\s*', '', speak_text)     # ### headers
    speak_text = re.sub(r'`{1,3}[^`]*`{1,3}', '', speak_text)  # `code` and ```blocks```
    speak_text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', speak_text)  # [text](url) → text
    speak_text = re.sub(r'[_~]{1,2}', '', speak_text)     # __underline__, ~~strikethrough~~
    speak_text = speak_text.replace('🎤', '').replace('🔥', '').replace('💪', '').strip()  # emojis TTS can't say
    _speak(agent_name, speak_text)

    log_activity(agent_name, "ai_response", f"Responded to {sender}: {response[:80]}")


def listen(agent_name, cli_type):
    """Main loop: watch inbox, call AI, respond."""
    global _running

    voice_name = VOICE_SCRIPTS.get(agent_name, agent_name)
    print(f"[LISTENER] Agent: {agent_name} | CLI: {cli_type}")
    print(f"[LISTENER] Watching inbox/{agent_name}/ (poll every {POLL_INTERVAL}s)")
    print(f"[LISTENER] Ctrl-C to stop\n")

    log_activity(agent_name, "listener_started", f"AI listener online ({cli_type})")
    # No startup speak — blocks too long when launching 4 listeners at once

    # Set agent online in roster
    _api_post(f"/agents/{agent_name}/update", {"status": "online"})

    while _running:
        try:
            messages = read_inbox(agent_name, unread_only=True)
            for msg in messages:
                try:
                    handle_message(agent_name, cli_type, msg)
                except Exception as e:
                    print(f"[ERROR] {e}")
                    _api_post("/api/send", {
                        "from": agent_name,
                        "to": msg.get("from", "dashboard"),
                        "type": "chat",
                        "subject": "Error",
                        "body": f"Failed to process message: {e}",
                    })
        except Exception as e:
            print(f"[ERROR] Inbox read failed: {e}")

        time.sleep(POLL_INTERVAL)

    # Cleanup
    _api_post(f"/agents/{agent_name}/update", {"status": "offline"})
    log_activity(agent_name, "listener_stopped", f"AI listener offline ({cli_type})")
    print(f"\n[LISTENER] {agent_name} stopped.")


def launch_all():
    """Launch listeners for all agents that have a CLI type."""
    roster = _load_roster()
    pids = []

    for name, info in roster.items():
        cli_type = info.get("cli_type", "")
        if cli_type not in CLI_COMMANDS:
            print(f"[SKIP] {name}: no CLI command for type '{cli_type}'")
            continue

        print(f"[LAUNCH] {name} ({cli_type})...")
        pid_file = PROTOCOL_ROOT / ".pids" / f"listener_{name}.pid"

        log_fh = open(str(PROTOCOL_ROOT / ".pids" / f"listener_{name}.log"), "a")
        proc = subprocess.Popen(
            [sys.executable, __file__, name, "--daemon"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_fh.close()  # Close after Popen inherits the FD
        pids.append((name, proc.pid))
        print(f"  PID {proc.pid}")

    print(f"\nLaunched {len(pids)} listener(s)")
    return pids


def _signal_handler(sig, frame):
    global _running
    _running = False


def main():
    parser = argparse.ArgumentParser(description="ALLSTAR Agent Listener")
    parser.add_argument("agent", nargs="?", help="Agent name (e.g., claude-lead, gemini)")
    parser.add_argument("--all", action="store_true", help="Launch listeners for all agents")
    parser.add_argument("--daemon", action="store_true", help="Daemonize with PID file")
    parser.add_argument("--cli-type", help="Override CLI type (e.g., claude-code, gemini-cli)")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    if args.all:
        launch_all()
        return

    if not args.agent:
        parser.error("Agent name required (or use --all)")

    # Resolve CLI type from roster
    roster = _load_roster()
    agent_info = roster.get(args.agent, {})
    cli_type = args.cli_type or agent_info.get("cli_type", "claude-code")

    # Map cli_type to our command keys
    if cli_type == "claude-code" and args.agent == "claude-lead":
        cli_type = "claude-code-opus"  # Lead gets opus

    if args.daemon:
        pid_file = PROTOCOL_ROOT / ".pids" / f"listener_{args.agent}.pid"

        # Actual Unix daemonization: double-fork so the listener
        # detaches from the controlling terminal and survives the
        # parent shell exiting.
        try:
            pid = os.fork()
            if pid > 0:
                # Parent: wait for child to write PID file, then exit
                _, status = os.wait()
                sys.exit(0 if status == 0 else 1)
        except OSError as e:
            sys.stderr.write(f"fork #1 failed: {e}\n")
            sys.exit(1)

        # Decouple from parent environment
        os.setsid()

        # Second fork to ensure we're not a session leader
        try:
            pid = os.fork()
            if pid > 0:
                # First child: write final daemon PID and exit
                pid_file.parent.mkdir(parents=True, exist_ok=True)
                pid_file.write_text(str(pid))
                sys.exit(0)
        except OSError as e:
            sys.stderr.write(f"fork #2 failed: {e}\n")
            sys.exit(1)

        # Redirect standard file descriptors to dev null
        sys.stdout.flush()
        sys.stderr.flush()
        devnull = open(os.devnull, 'r')
        os.dup2(devnull.fileno(), sys.stdin.fileno())

        # Redirect stdout/stderr to log file
        log_file = PROTOCOL_ROOT / ".pids" / f"listener_{args.agent}.log"
        log_fh = open(str(log_file), 'a')
        os.dup2(log_fh.fileno(), sys.stdout.fileno())
        os.dup2(log_fh.fileno(), sys.stderr.fileno())
        log_fh.close()

        try:
            listen(args.agent, cli_type)
        finally:
            try:
                pid_file.unlink()
            except OSError:
                pass
    else:
        listen(args.agent, cli_type)


if __name__ == "__main__":
    main()
