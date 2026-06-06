#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Shared Task Board Engine

A JSON-backed task board that any AI CLI can read and write.
Uses fcntl file locking for safe concurrent access.
Zero external dependencies — stdlib only.

Usage:
    python taskboard.py list [--status STATUS] [--owner OWNER] [-v]
    python taskboard.py create --title TITLE [--description DESC] [--priority PRIORITY] [--owner OWNER] [--dependencies 1,2]
    python taskboard.py update --id ID [--status STATUS] [--description DESC] [--output-ref PATH] [--owner OWNER]
    python taskboard.py claim --agent AGENT [--id ID]
    python taskboard.py get --id ID
"""

import argparse
import fcntl
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

try:
    from activity_log import log_activity
except ImportError:
    import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from activity_log import log_activity

# ── Constants ────────────────────────────────────────────────────────────────

TASKBOARD_PATH = Path(__file__).resolve().parent.parent / "taskboard.json"

VALID_STATUSES = {"pending", "in_progress", "completed", "blocked"}

PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# State machine: from_status -> set of allowed to_statuses
# Per spec: pending→in_progress→completed, pending→blocked, blocked→pending
VALID_TRANSITIONS = {
    "pending":     {"in_progress", "blocked"},
    "in_progress": {"completed", "blocked", "pending"},
    "blocked":     {"pending"},
    "completed":   set(),  # terminal
}

VALID_PRIORITIES = set(PRIORITY_ORDER.keys())

EMPTY_BOARD = {"version": "1.0", "tasks": [], "last_updated": None}

# ── File Locking ─────────────────────────────────────────────────────────────

@contextmanager
def locked_taskboard(readonly=False):
    """
    Context manager that yields (data, save_fn).

    - Acquires an exclusive (write) or shared (read) lock via fcntl.flock().
    - save_fn writes data back atomically (temp file + os.replace).
    - Lock is released when the context exits.
    """
    path = str(TASKBOARD_PATH)

    # Ensure the file exists with valid structure
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(EMPTY_BOARD, f, indent=2)
            f.write("\n")

    lock_path = path + ".lock"
    lock_fd = open(lock_path, "w")

    try:
        lock_type = fcntl.LOCK_SH if readonly else fcntl.LOCK_EX
        fcntl.flock(lock_fd.fileno(), lock_type)

        with open(path, "r") as f:
            data = json.load(f)

        def save(updated_data):
            """Atomic write: temp file in same dir, then os.replace."""
            if readonly:
                raise RuntimeError("Cannot save in readonly mode")
            updated_data["last_updated"] = _now_iso()
            dir_name = os.path.dirname(path)
            fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as tmp_f:
                    json.dump(updated_data, tmp_f, indent=2)
                    tmp_f.write("\n")
                os.replace(tmp_path, path)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

        yield data, save
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()

# ── Helpers ──────────────────────────────────────────────────────────────────

def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _next_task_id(tasks):
    """Return the next incrementing integer task_id."""
    if not tasks:
        return 1
    return max(t["task_id"] for t in tasks) + 1


def _find_task(tasks, task_id):
    """Find a task by ID. Returns (index, task) or (None, None)."""
    for i, t in enumerate(tasks):
        if t["task_id"] == task_id:
            return i, t
    return None, None


def _validate_status_transition(current, target):
    """Enforce the status state machine. Raises ValueError on invalid transition."""
    if target not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{target}'. Valid: {', '.join(sorted(VALID_STATUSES))}")
    allowed = VALID_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise ValueError(
            f"Invalid transition: '{current}' -> '{target}'. "
            f"Allowed from '{current}': {', '.join(sorted(allowed)) if allowed else 'none (terminal)'}"
        )

# ── Core Operations ─────────────────────────────────────────────────────────

def create_task(title, description="", priority="medium", owner="", dependencies=None, subtasks=None, plan_ref=""):
    """Create a new task with incrementing integer ID. Returns the created task dict."""
    if not title or not title.strip():
        raise ValueError("Title cannot be empty")
    if priority not in VALID_PRIORITIES:
        raise ValueError(f"Invalid priority '{priority}'. Valid: {', '.join(sorted(VALID_PRIORITIES))}")

    with locked_taskboard() as (data, save):
        task_id = _next_task_id(data["tasks"])

        # Validate dependencies exist
        deps = dependencies or []
        existing_ids = {t["task_id"] for t in data["tasks"]}
        for dep in deps:
            if dep not in existing_ids:
                raise ValueError(f"Dependency '{dep}' does not exist")

        task = {
            "task_id": task_id,
            "title": title.strip(),
            "description": description.strip() if description else "",
            "status": "pending",
            "owner": owner.strip() if owner else "",
            "priority": priority,
            "dependencies": deps,
            "output_ref": "",
            "subtasks": subtasks or [],
            "plan_ref": plan_ref,
            "progress": 0.0,
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
        }

        data["tasks"].append(task)
        save(data)

    log_activity("claude-lead", "task_created", f"Task [{task['task_id']}]: {title}")
    return task


def update_task(task_id, status=None, description=None, output_ref=None, owner=None):
    """Update an existing task. Enforces valid status transitions. Returns updated task."""
    with locked_taskboard() as (data, save):
        idx, task = _find_task(data["tasks"], task_id)
        if task is None:
            raise ValueError(f"Task '{task_id}' not found")

        if status is not None:
            _validate_status_transition(task["status"], status)
            task["status"] = status

        if description is not None:
            task["description"] = description.strip()

        if output_ref is not None:
            task["output_ref"] = output_ref.strip()

        if owner is not None:
            task["owner"] = owner.strip()

        task["updated_at"] = _now_iso()
        data["tasks"][idx] = task
        save(data)

    log_activity("claude-lead", "task_updated", f"Task [{task_id}] -> {task['status']}")
    return task


def update_subtask(task_id, step_index, checked):
    """Update a subtask step's completion status.

    Returns updated task dict with recalculated progress.
    """
    with locked_taskboard() as (data, save):
        idx, task = _find_task(data["tasks"], task_id)
        if task is None:
            raise ValueError(f"Task {task_id} not found")

        subtasks = task.get("subtasks", [])
        if step_index < 0 or step_index >= len(subtasks):
            raise ValueError(f"Step index {step_index} out of range")

        subtasks[step_index]["checked"] = bool(checked)

        # Recalculate progress
        total = len(subtasks)
        done = sum(1 for s in subtasks if s.get("checked"))
        task["progress"] = done / total if total > 0 else 0.0
        task["updated_at"] = _now_iso()

        data["tasks"][idx] = task
        save(data)

    return task


def claim_task(agent_name, task_id=None):
    """
    Claim a task for an agent. Sets owner and moves to in_progress.

    If task_id is given, claim that specific task.
    If task_id is None, auto-claim the highest-priority unclaimed pending task.
    """
    if not agent_name or not agent_name.strip():
        raise ValueError("Agent name cannot be empty")

    with locked_taskboard() as (data, save):
        if task_id is not None:
            # Claim a specific task
            idx, task = _find_task(data["tasks"], task_id)
            if task is None:
                raise ValueError(f"Task '{task_id}' not found")
        else:
            # Auto-claim: find highest-priority unclaimed pending task
            candidates = [
                (i, t) for i, t in enumerate(data["tasks"])
                if t["status"] == "pending" and not t["owner"]
            ]
            if not candidates:
                raise ValueError("No unclaimed pending tasks available")

            # Sort by priority (critical=0 first, low=3 last), then by task_id (oldest first)
            candidates.sort(key=lambda x: (PRIORITY_ORDER.get(x[1]["priority"], 99), x[1]["task_id"]))
            idx, task = candidates[0]

        if task["status"] != "pending":
            raise ValueError(f"Can only claim pending tasks. Task '{task['task_id']}' is '{task['status']}'")

        if task["owner"] and task["owner"] != agent_name:
            raise ValueError(f"Task '{task['task_id']}' is already owned by '{task['owner']}'")

        # Check dependencies are completed
        dep_ids = set(task.get("dependencies", []))
        if dep_ids:
            for t in data["tasks"]:
                if t["task_id"] in dep_ids and t["status"] != "completed":
                    raise ValueError(
                        f"Cannot claim: dependency '{t['task_id']}' ({t['title']}) "
                        f"is '{t['status']}', must be 'completed'"
                    )

        task["owner"] = agent_name.strip()
        task["status"] = "in_progress"
        task["updated_at"] = _now_iso()
        data["tasks"][idx] = task
        save(data)

    log_activity(agent_name, "task_claimed", f"Task [{task['task_id']}] claimed by {agent_name}")
    return task


def list_tasks(filter_status=None, filter_owner=None):
    """List tasks, optionally filtered by status and/or owner."""
    with locked_taskboard(readonly=True) as (data, _):
        tasks = data["tasks"]

        if filter_status:
            if filter_status not in VALID_STATUSES:
                raise ValueError(f"Invalid status filter '{filter_status}'")
            tasks = [t for t in tasks if t["status"] == filter_status]

        if filter_owner:
            tasks = [t for t in tasks if t["owner"] == filter_owner]

        return tasks


def get_task(task_id):
    """Get a single task by ID."""
    with locked_taskboard(readonly=True) as (data, _):
        _, task = _find_task(data["tasks"], task_id)
        if task is None:
            raise ValueError(f"Task '{task_id}' not found")
        return task


def delete_task(task_id):
    """Delete a task by ID."""
    with locked_taskboard() as (data, save):
        tasks = data.get("tasks", [])
        original_len = len(tasks)
        data["tasks"] = [t for t in tasks if t["task_id"] != task_id]
        if len(data["tasks"]) == original_len:
            raise ValueError(f"Task {task_id} not found")
        save(data)
    return {"deleted": task_id}

# ── CLI ──────────────────────────────────────────────────────────────────────

def _format_task(task, verbose=False):
    """Format a task for terminal display."""
    status_icons = {
        "pending": "○",
        "in_progress": "◉",
        "completed": "✓",
        "blocked": "✗",
    }
    icon = status_icons.get(task["status"], "?")
    priority_markers = {"critical": "!!!", "high": "!!", "medium": "!", "low": ""}
    pri = priority_markers.get(task["priority"], "")

    line = f"  {icon} [{task['task_id']}] {task['title']}"
    if pri:
        line += f" {pri}"
    if task["owner"]:
        line += f"  (owner: {task['owner']})"

    if verbose:
        if task["description"]:
            line += f"\n    desc: {task['description']}"
        if task["dependencies"]:
            line += f"\n    deps: {', '.join(str(d) for d in task['dependencies'])}"
        if task["output_ref"]:
            line += f"\n    output: {task['output_ref']}"
        line += f"\n    created: {task['created_at']}"
        line += f"\n    updated: {task['updated_at']}"

    return line


def cli_list(args):
    tasks = list_tasks(filter_status=args.status, filter_owner=args.owner)
    if not tasks:
        print("No tasks found.")
        return

    grouped = {}
    for t in tasks:
        grouped.setdefault(t["status"], []).append(t)

    for status in ["in_progress", "pending", "blocked", "completed"]:
        group = grouped.get(status, [])
        if group:
            print(f"\n{status.upper()} ({len(group)})")
            for t in group:
                print(_format_task(t, verbose=getattr(args, 'verbose', False)))
    print()


def cli_create(args):
    deps = [int(d.strip()) for d in args.dependencies.split(",") if d.strip()] if args.dependencies else []
    task = create_task(
        title=args.title,
        description=args.description or "",
        priority=args.priority or "medium",
        owner=args.owner or "",
        dependencies=deps,
    )
    print(f"Created task [{task['task_id']}]: {task['title']}")


def cli_update(args):
    task = update_task(
        task_id=int(args.id),
        status=args.status,
        description=args.description,
        output_ref=args.output_ref,
        owner=args.owner,
    )
    print(f"Updated task [{task['task_id']}]: status={task['status']}")


def cli_claim(args):
    tid = int(args.id) if args.id else None
    task = claim_task(agent_name=args.agent, task_id=tid)
    print(f"Task [{task['task_id']}] claimed by '{task['owner']}' — now in_progress")


def cli_get(args):
    task = get_task(task_id=int(args.id))
    print(_format_task(task, verbose=True))


def main():
    parser = argparse.ArgumentParser(
        description="ALLSTAR PROTOCOL — Shared Task Board",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List tasks")
    p_list.add_argument("--status", choices=sorted(VALID_STATUSES), help="Filter by status")
    p_list.add_argument("--owner", help="Filter by owner")
    p_list.add_argument("-v", "--verbose", action="store_true", help="Show full details")
    p_list.set_defaults(func=cli_list)

    # create
    p_create = sub.add_parser("create", help="Create a task")
    p_create.add_argument("--title", required=True, help="Task title")
    p_create.add_argument("--description", help="Task description")
    p_create.add_argument("--priority", choices=sorted(VALID_PRIORITIES), default="medium")
    p_create.add_argument("--owner", help="Assign to agent")
    p_create.add_argument("--dependencies", help="Comma-separated task IDs (integers)")
    p_create.set_defaults(func=cli_create)

    # update
    p_update = sub.add_parser("update", help="Update a task")
    p_update.add_argument("--id", required=True, help="Task ID (integer)")
    p_update.add_argument("--status", choices=sorted(VALID_STATUSES))
    p_update.add_argument("--description")
    p_update.add_argument("--output-ref", help="Path to output file in outbox/")
    p_update.add_argument("--owner")
    p_update.set_defaults(func=cli_update)

    # claim
    p_claim = sub.add_parser("claim", help="Claim a task (auto-assigns highest priority if no --id)")
    p_claim.add_argument("--agent", required=True, help="Agent name claiming the task")
    p_claim.add_argument("--id", help="Task ID (optional — omit to auto-claim)")
    p_claim.set_defaults(func=cli_claim)

    # get
    p_get = sub.add_parser("get", help="Get task details")
    p_get.add_argument("--id", required=True, help="Task ID (integer)")
    p_get.set_defaults(func=cli_get)

    args = parser.parse_args()

    try:
        args.func(args)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Taskboard corrupt: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
