#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Orchestrator

Master coordinator that deploys agents, assigns tasks, collects results,
and manages the full lifecycle of a multi-CLI team.

Usage:
    python orchestrator.py deploy [--cli gemini,qwen,vibe]   Deploy available CLIs
    python orchestrator.py assign <agent> <task>              Assign task to agent
    python orchestrator.py status                             Show full team status
    python orchestrator.py collect [--task-id ID]             Collect results
    python orchestrator.py broadcast <message>                Send to all agents
    python orchestrator.py shutdown [agent]                   Shutdown agent(s)
    python orchestrator.py roster                             Show agent roster
    python orchestrator.py context                            Show total context window
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

# Import sibling modules
sys.path.insert(0, str(Path(__file__).resolve().parent))
from taskboard import create_task, list_tasks
from message_bus import send_message, read_inbox, collect_results, clear_inbox
from cli_launcher import launch, detect_available, list_running, kill_agent, cleanup_dead, tail_log
from voice_router import speak
from roster import (
    get_roster, get_online, register, deregister,
    update_status, total_context, print_roster,
)

BASE_DIR = Path(__file__).resolve().parent.parent


def _now():
    return datetime.now(timezone.utc).isoformat()


# ── Deploy ──────────────────────────────────────────────────────────

def deploy_team(cli_names=None):
    """Launch all available (or specified) CLIs as idle agents.

    This registers them in the roster and launches them with a
    'standby' prompt so they're ready to receive tasks.
    """
    available = detect_available()

    if cli_names:
        targets = {k: v for k, v in available.items() if k in cli_names}
    else:
        targets = available

    if not targets:
        print("No CLIs available to deploy.")
        return []

    deployed = []
    for cli_name, bin_path in targets.items():
        print(f"Deploying {cli_name} ({bin_path})...")

        # Launch with standby instructions
        standby_task = (
            f"You are agent '{cli_name}' on standby. "
            f"Check your inbox at {BASE_DIR}/inbox/{cli_name}/ for tasks. "
            f"When you find a task file, execute it and write results to {BASE_DIR}/outbox/. "
            f"If no task is found, report 'standing by' and exit."
        )
        result = launch(cli_name, cli_name, standby_task)

        if "error" in result:
            print(f"  FAILED: {result['error']}")
        else:
            print(f"  OK: PID {result['pid']}")
            # Update roster
            update_status(cli_name, "online")
            deployed.append(cli_name)

    # Announce via lead voice
    if deployed:
        speak("claude-lead", f"Deployed {len(deployed)} agents: {', '.join(deployed)}")

    return deployed


# ── Assign ──────────────────────────────────────────────────────────

def assign_task(agent_name, task_title, task_description="", priority="medium"):
    """Create a task, assign it to an agent, and send it to their inbox."""
    # Create on the task board
    task = create_task(
        title=task_title,
        description=task_description,
        priority=priority,
        owner=agent_name,
    )

    # Send to agent's inbox
    send_message(
        from_agent="claude-lead",
        to_agent=agent_name,
        msg_type="task",
        subject=task_title,
        body=task_description or task_title,
        metadata={"task_id": task["task_id"], "priority": priority},
    )

    # Update roster
    update_status(agent_name, "busy")

    print(f"Task [{task['task_id']}] assigned to {agent_name}: {task_title}")
    return task


# ── Status ──────────────────────────────────────────────────────────

def show_status():
    """Display comprehensive team status."""
    print("\n" + "=" * 70)
    print("ALLSTAR PROTOCOL — TEAM STATUS")
    print("=" * 70)

    # Roster
    agents = get_roster()
    print_roster(agents)

    # Running processes
    running = list_running()
    if running:
        print(f"\nRunning Processes ({len(running)}):")
        for r in running:
            alive = "ALIVE" if r.get("alive") else "DEAD"
            name = r.get("cli", r.get("agent", "unknown"))
            print(f"  [{alive}] {name} (PID {r['pid']})")
    else:
        print("\nNo running processes.")

    # Task board
    tasks = list_tasks()
    if tasks:
        by_status = {}
        for t in tasks:
            by_status.setdefault(t["status"], []).append(t)
        print(f"\nTask Board ({len(tasks)} tasks):")
        for status in ["in_progress", "pending", "blocked", "completed"]:
            group = by_status.get(status, [])
            if group:
                print(f"  {status.upper()}: {len(group)}")
                for t in group:
                    owner = f" ({t['owner']})" if t['owner'] else ""
                    print(f"    [{t['task_id']}] {t['title']}{owner}")
    else:
        print("\nTask board empty.")

    # Check lead inbox
    messages = read_inbox("claude-lead", unread_only=True)
    if messages:
        print(f"\nUnread messages for lead: {len(messages)}")
        for m in messages:
            print(f"  From {m.get('from', '?')}: {m.get('subject', '(no subject)')}")

    # Context window
    ctx = total_context()
    online = get_online()
    print(f"\nTotal Context: {ctx:,} tokens ({len(online)} online agents)")
    print("=" * 70)


# ── Collect ─────────────────────────────────────────────────────────

def collect(task_id=None):
    """Collect and display results from the outbox."""
    results = collect_results(task_id=task_id)
    if not results:
        print("No results found.")
        return []

    print(f"\nCollected {len(results)} result(s):")
    for r in results:
        print(f"\n--- [{r['task_id']}] from {r['agent']} ({r['format']}) ---")
        # Show first 500 chars of content
        content = r["content"]
        if len(content) > 500:
            print(content[:500] + "\n... (truncated)")
        else:
            print(content)

    return results


# ── Broadcast ───────────────────────────────────────────────────────

def broadcast(message, msg_type="status"):
    """Send a message to all online agents."""
    online = get_online()
    sent = 0
    for agent_name in online:
        if agent_name == "claude-lead":
            continue
        send_message(
            from_agent="claude-lead",
            to_agent=agent_name,
            msg_type=msg_type,
            subject="Broadcast",
            body=message,
        )
        sent += 1
    print(f"Broadcast sent to {sent} agent(s).")
    return sent


# ── Shutdown ────────────────────────────────────────────────────────

def shutdown(agent_name=None):
    """Gracefully shutdown one or all agents."""
    if agent_name:
        targets = [agent_name]
    else:
        online = get_online()
        targets = [n for n in online if n != "claude-lead"]

    for name in targets:
        # Send shutdown message
        send_message(
            from_agent="claude-lead",
            to_agent=name,
            msg_type="shutdown",
            subject="Shutdown requested",
            body="Mission complete. Wrap up and exit.",
        )
        # Kill process if running
        result = kill_agent(agent_name=name)
        if "error" not in result:
            print(f"  {name}: terminated (PID {result.get('pid', '?')})")
        else:
            print(f"  {name}: {result.get('status', result.get('error', 'unknown'))}")

        # Update roster
        update_status(name, "offline")

    # Cleanup dead PIDs
    cleaned = cleanup_dead()
    if cleaned:
        print(f"Cleaned up: {', '.join(cleaned)}")

    speak("claude-lead", f"Shutdown complete. {len(targets)} agents stopped.")


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "deploy":
        cli_names = None
        if len(sys.argv) > 2 and sys.argv[2] == "--cli":
            cli_names = sys.argv[3].split(",") if len(sys.argv) > 3 else None
        deploy_team(cli_names)

    elif cmd == "assign":
        if len(sys.argv) < 4:
            print("Usage: orchestrator.py assign <agent> <task_title> [description] [priority]")
            sys.exit(1)
        agent = sys.argv[2]
        title = sys.argv[3]
        desc = sys.argv[4] if len(sys.argv) > 4 else ""
        priority = sys.argv[5] if len(sys.argv) > 5 else "medium"
        assign_task(agent, title, desc, priority)

    elif cmd == "status":
        show_status()

    elif cmd == "collect":
        tid = None
        if len(sys.argv) > 2 and sys.argv[2] == "--task-id":
            tid = sys.argv[3] if len(sys.argv) > 3 else None
        collect(tid)

    elif cmd == "broadcast":
        if len(sys.argv) < 3:
            print("Usage: orchestrator.py broadcast <message>")
            sys.exit(1)
        broadcast(" ".join(sys.argv[2:]))

    elif cmd == "shutdown":
        agent = sys.argv[2] if len(sys.argv) > 2 else None
        shutdown(agent)

    elif cmd == "roster":
        agents = get_roster()
        print_roster(agents)

    elif cmd == "context":
        ctx = total_context()
        online = get_online()
        print(f"Total context (online): {ctx:,} tokens ({len(online)} agents)")
        print(f"Total context (all): {sum(a['context_window'] for a in get_roster().values()):,} tokens")

    elif cmd == "detect":
        available = detect_available()
        print("Available CLIs:")
        for name, path in available.items():
            print(f"  {name}: {path}")

    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
