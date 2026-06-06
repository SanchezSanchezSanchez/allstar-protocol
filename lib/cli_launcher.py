#!/usr/bin/env python3
"""ALLSTAR Protocol — CLI Launcher

Launches external AI CLIs via launcher scripts with protocol injection.
Manages background processes with PID tracking.

Usage:
    python cli_launcher.py detect                    — show available CLIs
    python cli_launcher.py launch <cli> <agent> <task_content>  — launch agent
    python cli_launcher.py list                      — list tracked agents
    python cli_launcher.py kill <agent_name>         — terminate agent by name
    python cli_launcher.py tail <agent_name> [lines] — read agent log
    python cli_launcher.py cleanup                   — remove dead PID files
"""

import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from activity_log import log_activity
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from activity_log import log_activity

BASE_DIR = Path(__file__).resolve().parent.parent
PIDS_DIR = BASE_DIR / ".pids"
LAUNCHERS_DIR = BASE_DIR / "launchers"
INBOX_DIR = BASE_DIR / "inbox"
OUTBOX_DIR = BASE_DIR / "outbox"

# CLI registry: name -> binary name
CLI_REGISTRY = {
    "claude-code": "claude",
    "claude-desktop": "claude",
    "gemini": "gemini",
    "qwen": "qwen",
    "codex": "codex",
}

# Default voice scripts per CLI (used when no voice_script is provided)
VOICE_SCRIPTS = {
    "claude-code": "/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/bin/speak_code.sh",
    "claude-desktop": "/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/bin/speak_desktop.sh",
    "gemini": "/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/bin/speak_teammate_gemini.sh",
    "qwen": "/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/bin/speak_teammate_qwen.sh",
    "codex": "/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/bin/speak_codex.sh",
}


def _ensure_dirs():
    """Ensure required directories exist."""
    PIDS_DIR.mkdir(exist_ok=True)
    OUTBOX_DIR.mkdir(exist_ok=True)


def detect_available() -> dict:
    """Detect which CLIs are installed and available on this system."""
    available = {}
    for name, binary in CLI_REGISTRY.items():
        path = shutil.which(binary)
        if path:
            available[name] = path
    return available


def launch(cli_name: str, agent_name: str, task_content: str, voice_script: str = "") -> dict:
    """Launch a CLI agent via its launcher script.

    Args:
        cli_name: Which CLI to use (gemini, qwen, vibe, opencode, codex, aider)
        agent_name: Agent identity name (e.g., "researcher", "coder")
        task_content: The task description
        voice_script: Path to voice script (optional, uses default if empty)

    Returns:
        dict with agent, pid, log_path, status
    """
    _ensure_dirs()

    if cli_name not in CLI_REGISTRY:
        return {"error": f"Unknown CLI: {cli_name}. Available: {list(CLI_REGISTRY.keys())}"}

    launcher = LAUNCHERS_DIR / f"launch_{cli_name}.sh"
    if not launcher.exists():
        return {"error": f"Launcher script not found: {launcher}"}

    if not shutil.which(CLI_REGISTRY[cli_name]):
        return {"error": f"{cli_name} binary not found in PATH"}

    # Write task content to inbox as a file
    inbox_path = INBOX_DIR / agent_name
    inbox_path.mkdir(parents=True, exist_ok=True)
    task_file = inbox_path / f"task_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
    task_file.write_text(task_content)

    # Resolve voice script
    if not voice_script:
        voice_script = VOICE_SCRIPTS.get(cli_name, "")

    # Call the launcher script: launch_<cli>.sh <agent_name> <task_file> [voice_script]
    cmd = [str(launcher), agent_name, str(task_file)]
    if voice_script:
        cmd.append(voice_script)

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if result.returncode != 0:
        return {
            "error": f"Launcher failed: {result.stderr.strip()}",
            "stdout": result.stdout.strip(),
        }

    # Read back the PID from the .pid file the launcher wrote
    pid_file = PIDS_DIR / f"{agent_name}.pid"
    pid = None
    if pid_file.exists():
        try:
            info = json.loads(pid_file.read_text())
            pid = info.get("pid")
        except json.JSONDecodeError:
            pass

    launch_result = {
        "agent": agent_name,
        "cli": cli_name,
        "pid": pid,
        "log_path": str(PIDS_DIR / f"{agent_name}.log"),
        "status": "launched",
        "output": result.stdout.strip(),
    }
    log_activity(agent_name, "agent_launched", f"{cli_name} launched as {agent_name} (PID {pid})")
    return launch_result


def list_running() -> list:
    """List all tracked CLI agents and their alive/dead status."""
    _ensure_dirs()
    agents = []

    for pid_file in PIDS_DIR.glob("*.pid"):
        try:
            raw = pid_file.read_text().strip()
            # Support both JSON dict and plain PID int formats
            try:
                info = json.loads(raw)
                if isinstance(info, int):
                    info = {"pid": info, "agent": pid_file.stem}
                pid = info["pid"]
            except (json.JSONDecodeError, ValueError):
                pid = int(raw)
                info = {"pid": pid, "agent": pid_file.stem}
            try:
                os.kill(pid, 0)
                info["alive"] = True
            except OSError:
                info["alive"] = False
            agents.append(info)
        except (KeyError, ValueError):
            continue

    return agents


def kill_agent(agent_name: str) -> dict:
    """Terminate an agent by name.

    Args:
        agent_name: The agent identity name

    Returns:
        dict with status
    """
    _ensure_dirs()

    pid_file = PIDS_DIR / f"{agent_name}.pid"
    if not pid_file.exists():
        return {"error": f"No PID file for agent '{agent_name}'"}

    try:
        info = json.loads(pid_file.read_text())
        pid = info["pid"]
        tmux_session = info.get("tmux_session")
    except (json.JSONDecodeError, KeyError):
        pid_file.unlink()
        return {"error": f"Corrupt PID file for '{agent_name}', removed"}

    # Agents launched via tmux must be killed with tmux kill-session.
    # os.kill() on $$ (the shell launcher PID) hits a dead process — the tmux
    # session keeps running. Use tmux kill-session as the authoritative kill path.
    if tmux_session:
        result = subprocess.run(
            ["tmux", "kill-session", "-t", tmux_session],
            capture_output=True,
        )
        pid_file.unlink()
        if result.returncode == 0:
            log_activity(agent_name, "agent_killed", f"{agent_name} tmux session {tmux_session} killed")
            return {"agent": agent_name, "pid": pid, "tmux_session": tmux_session, "status": "terminated"}
        else:
            log_activity(agent_name, "agent_killed", f"{agent_name} tmux session {tmux_session} not found (already dead)")
            return {"agent": agent_name, "pid": pid, "tmux_session": tmux_session, "status": "already_dead"}

    try:
        os.kill(pid, signal.SIGTERM)
        pid_file.unlink()
        log_activity(agent_name, "agent_killed", f"{agent_name} terminated (PID {pid})")
        return {"agent": agent_name, "pid": pid, "status": "terminated"}
    except ProcessLookupError:
        pid_file.unlink()
        log_activity(agent_name, "agent_killed", f"{agent_name} already dead (PID {pid})")
        return {"agent": agent_name, "pid": pid, "status": "already_dead"}
    except PermissionError:
        return {"agent": agent_name, "pid": pid, "status": "permission_denied"}


def tail_log(agent_name: str, lines: int = 50) -> str:
    """Read the last N lines of an agent's log."""
    log_path = PIDS_DIR / f"{agent_name}.log"
    if not log_path.exists():
        return f"No log file for agent '{agent_name}'"
    content = log_path.read_text()
    log_lines = content.splitlines()
    return "\n".join(log_lines[-lines:])


def cleanup_dead() -> list:
    """Remove PID files for agents that are no longer running."""
    _ensure_dirs()
    cleaned = []
    for pid_file in PIDS_DIR.glob("*.pid"):
        try:
            info = json.loads(pid_file.read_text())
            pid = info["pid"]
            try:
                os.kill(pid, 0)
            except OSError:
                pid_file.unlink()
                cleaned.append(info.get("agent", pid_file.stem))
        except (json.JSONDecodeError, KeyError):
            pid_file.unlink()
            cleaned.append(pid_file.stem)
    return cleaned


# --- CLI entrypoint ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]

    if command == "detect":
        available = detect_available()
        for name, path in available.items():
            print(f"  {name:12s} → {path}")
        if not available:
            print("  No CLIs found.")

    elif command == "list":
        agents = list_running()
        if not agents:
            print("No agents tracked.")
        for a in agents:
            status = "ALIVE" if a.get("alive") else "DEAD"
            name = a.get("agent", a.get("cli", "?"))
            print(f"  [{status}] {name} via {a.get('cli', '?')} (PID {a['pid']})")

    elif command == "launch":
        if len(sys.argv) < 5:
            print("Usage: cli_launcher.py launch <cli_name> <agent_name> <task_content>")
            sys.exit(1)
        result = launch(sys.argv[2], sys.argv[3], " ".join(sys.argv[4:]))
        print(json.dumps(result, indent=2))

    elif command == "kill":
        if len(sys.argv) < 3:
            print("Usage: cli_launcher.py kill <agent_name>")
            sys.exit(1)
        result = kill_agent(sys.argv[2])
        print(json.dumps(result, indent=2))

    elif command == "tail":
        if len(sys.argv) < 3:
            print("Usage: cli_launcher.py tail <agent_name> [lines]")
            sys.exit(1)
        lines = int(sys.argv[3]) if len(sys.argv) > 3 else 50
        print(tail_log(sys.argv[2], lines))

    elif command == "cleanup":
        cleaned = cleanup_dead()
        if cleaned:
            print(f"Cleaned: {', '.join(cleaned)}")
        else:
            print("Nothing to clean.")

    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)
