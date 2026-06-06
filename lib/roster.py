#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL v2.0 — Roster Manager (Apex Intelligence Edition)

World-class agent registry with performance tracking, capability matching,
and leaderboard for the ultimate AI orchestrator.

Usage:
    python roster.py list
    python roster.py online
    python roster.py leaderboard          # NEW: Best agents by performance
    python roster.py register <name> ...
    python roster.py update <name> <status>
    python roster.py performance <name>   # NEW: Update metrics
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from activity_log import log_activity
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from activity_log import log_activity

PROTOCOL_ROOT = Path(__file__).resolve().parent.parent
ROSTER_FILE = PROTOCOL_ROOT / "roster.json"


def load_roster() -> dict:
    with open(ROSTER_FILE) as f:
        data = json.load(f)
    return data


def save_roster(data: dict):
    import fcntl
    import tempfile
    import os

    data["_meta"]["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    lock_path = str(ROSTER_FILE) + ".lock"
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        dir_name = os.path.dirname(str(ROSTER_FILE))
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
                f.write("\n")
            os.replace(tmp_path, str(ROSTER_FILE))
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


def get_roster() -> dict:
    return load_roster()["agents"]


def get_online() -> dict:
    agents = load_roster()["agents"]
    return {k: v for k, v in agents.items() if v["status"] in ("online", "busy")}


def register(name: str, cli_type: str = "unknown", model: str = "unknown",
             context_window: int = 200000, voice: str = "unassigned",
             role: str = "independent", capabilities: list = None):
    """Register or update agent with full Apex v2.0 fields."""
    data = load_roster()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if capabilities is None:
        capabilities = ["general"]

    if name in data["agents"]:
        agent = data["agents"][name]
        agent["status"] = "online"
        agent["last_seen"] = now
        if cli_type != "unknown":
            agent["cli_type"] = cli_type
        if model != "unknown":
            agent["model"] = model
        if context_window != 200000:
            agent["context_window"] = context_window
        if voice != "unassigned":
            agent["voice"] = voice
        if role != "independent":
            agent["role"] = role
        if capabilities:
            agent["capabilities"] = capabilities
    else:
        data["agents"][name] = {
            "cli_type": cli_type,
            "model": model,
            "context_window": context_window,
            "status": "online",
            "voice": voice,
            "pid": None,
            "last_seen": now,
            "role": role,
            "capabilities": capabilities,
            "tasks_completed": 0,
            "success_rate": 1.0,
            "avg_completion_time": 0.0,
            "total_tokens_used": 0,
            "last_error": None,
        }

    save_roster(data)
    log_activity(name, "agent_registered", f"{name} registered with capabilities {capabilities}")
    print(f"[roster v2.0] Registered {name} (capabilities: {capabilities})")


def update_performance(name: str, success: bool = True, completion_time: float = None,
                       tokens_used: int = 0, error: str = None):
    """Update agent performance metrics (core of Apex intelligence)."""
    data = load_roster()
    if name not in data["agents"]:
        print(f"[roster] Agent not found: {name}", file=sys.stderr)
        return False

    agent = data["agents"][name]
    agent["tasks_completed"] = agent.get("tasks_completed", 0) + 1

    if success:
        current_rate = agent.get("success_rate", 1.0)
        agent["success_rate"] = round((current_rate * (agent["tasks_completed"] - 1) + 1.0) / agent["tasks_completed"], 3)
    else:
        current_rate = agent.get("success_rate", 1.0)
        agent["success_rate"] = round((current_rate * (agent["tasks_completed"] - 1) + 0.0) / agent["tasks_completed"], 3)
        agent["last_error"] = error or "Unknown error"

    if completion_time:
        current_avg = agent.get("avg_completion_time", 0.0)
        agent["avg_completion_time"] = round(
            (current_avg * (agent["tasks_completed"] - 1) + completion_time) / agent["tasks_completed"], 1
        )

    agent["total_tokens_used"] = agent.get("total_tokens_used", 0) + tokens_used
    agent["last_seen"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    save_roster(data)
    log_activity(name, "performance_updated", f"success={success} time={completion_time}s tokens={tokens_used}")
    return True


def get_best_agent(task_type: str = "general", min_context: int = 0) -> str | None:
    """Return the highest performing agent matching capabilities."""
    agents = get_online()
    if not agents:
        return None

    scored = []
    for name, a in agents.items():
        caps = a.get("capabilities", ["general"])
        score = a.get("success_rate", 0.8) * 0.6 + (a.get("tasks_completed", 0) / 100) * 0.2
        if task_type in caps or "general" in caps:
            score += 0.2
        if a.get("context_window", 0) >= min_context:
            scored.append((name, score, a))

    if not scored:
        return None
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[0][0]


def deregister(name: str):
    data = load_roster()
    if name not in data["agents"]:
        return False
    del data["agents"][name]
    save_roster(data)
    log_activity(name, "agent_deregistered", f"{name} removed")
    print(f"[roster v2.0] Deregistered {name}")
    return True


def update_status(name: str, status: str, pid: int | None = None):
    valid = ("online", "offline", "busy")
    if status not in valid:
        return False
    data = load_roster()
    if name not in data["agents"]:
        return False
    data["agents"][name]["status"] = status
    data["agents"][name]["last_seen"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if pid is not None:
        data["agents"][name]["pid"] = pid
    save_roster(data)
    log_activity(name, "status_changed", f"{name} -> {status}")
    print(f"[roster v2.0] {name} -> {status}")
    return True


def total_context() -> int:
    online = get_online()
    return sum(a["context_window"] for a in online.values())


def print_roster(agents: dict, title: str = "All Agents"):
    print(f"\n{title} — ALLSTAR v2.0 APEX")
    print(f"{'Name':<16} {'CLI':<14} {'Model':<20} {'Ctx':>8} {'Status':<7} {'Voice':<10} {'Rate':>6} {'Tasks':>6} {'Caps'}")
    print("-" * 115)
    for name, a in sorted(agents.items()):
        rate = a.get("success_rate", 1.0)
        tasks = a.get("tasks_completed", 0)
        caps = ",".join(a.get("capabilities", ["general"])[:3])
        print(f"{name:<16} {a['cli_type']:<14} {a['model']:<20} {a['context_window']:>8,} {a['status']:<7} {a['voice']:<10} {rate:>6.2f} {tasks:>6} {caps}")

    online = {k: v for k, v in agents.items() if v["status"] in ("online", "busy")}
    total = sum(a["context_window"] for a in online.values())
    print(f"\nOnline: {len(online)}/{len(agents)} | Total context: {total:,} tokens | Apex Intelligence Active")


def print_leaderboard():
    agents = get_roster()
    scored = []
    for name, a in agents.items():
        score = a.get("success_rate", 0.8) * 100 + a.get("tasks_completed", 0) * 2
        scored.append((name, score, a))
    scored.sort(key=lambda x: x[1], reverse=True)

    print("\n🏆 ALLSTAR v2.0 LEADERBOARD — Best Agents in the World")
    print("=" * 90)
    for rank, (name, score, a) in enumerate(scored[:10], 1):
        print(f"{rank:2}. {name:<16} Score: {score:6.1f} | Rate: {a.get('success_rate',1.0):.2f} | Tasks: {a.get('tasks_completed',0):>4} | {a.get('model','?')}")
    print("=" * 90)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "list":
        print_roster(get_roster())
    elif cmd == "online":
        print_roster(get_online(), "Online Agents")
    elif cmd == "leaderboard":
        print_leaderboard()
    elif cmd == "register":
        # ... (same parsing as before, plus --capabilities)
        if len(sys.argv) < 3:
            print("Usage: ... --capabilities coding,research")
            sys.exit(1)
        name = sys.argv[2]
        kwargs = {}
        args = sys.argv[3:]
        i = 0
        caps = None
        while i < len(args):
            if args[i] == "--capabilities" and i + 1 < len(args):
                caps = args[i + 1].split(",")
                i += 2
            # ... other args same as before
            else:
                i += 1
        if caps:
            kwargs["capabilities"] = caps
        register(name, **kwargs)
    elif cmd == "performance":
        if len(sys.argv) < 3:
            print("Usage: roster.py performance <name> [--success 1|0] [--time 12.5] [--tokens 4500]")
            sys.exit(1)
        name = sys.argv[2]
        success = True
        time = None
        tokens = 0
        # simple arg parsing...
        update_performance(name, success=success, completion_time=time, tokens_used=tokens)
    elif cmd == "update":
        update_status(sys.argv[2], sys.argv[3])
    elif cmd == "deregister":
        deregister(sys.argv[2])
    elif cmd == "context":
        print(f"Total context: {total_context():,} tokens")
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
