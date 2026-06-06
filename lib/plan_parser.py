# lib/plan_parser.py
"""Parse superpowers plan documents into structured task data."""

import re
from pathlib import Path


def parse_plan(markdown: str) -> dict:
    """Parse a plan markdown string into structured data.

    Returns:
        {
            title: str,
            goal: str,
            tasks: [{title, task_number, steps: [{description, checked, step_number}], files: [str]}],
            error: str | None,
        }
    """
    lines = markdown.split("\n")

    # Extract title from first # heading
    title = ""
    for line in lines:
        if line.startswith("# ") and not line.startswith("##"):
            title = line[2:].strip()
            break

    # Extract goal
    goal = ""
    for line in lines:
        if line.startswith("**Goal:**"):
            goal = line.replace("**Goal:**", "").strip()
            break

    # Split into task blocks by ### Task N:
    task_pattern = re.compile(r'^#{2,3} Task (\d+):\s*(.+)$')

    tasks = []
    current_task = None

    for line in lines:
        task_match = task_pattern.match(line)
        if task_match:
            if current_task:
                tasks.append(current_task)
            current_task = {
                "task_number": int(task_match.group(1)),
                "title": task_match.group(2).strip(),
                "steps": [],
                "files": [],
            }
            continue

        if current_task is None:
            continue

        # Parse steps: - [ ] **Step N: description** or - [x] **Step N: description**
        step_match = re.match(r'^- \[([ xX])\] \*\*Step \d+:\s*(.+?)\*\*', line)
        if step_match:
            checked = step_match.group(1).lower() == 'x'
            desc = step_match.group(2).strip()
            current_task["steps"].append({
                "description": desc,
                "checked": checked,
                "step_number": len(current_task["steps"]) + 1,
            })
            continue

        # Parse files: - Create/Modify/Test: `path`
        file_match = re.match(r'^- (?:Create|Modify|Test):\s*`(.+?)`', line)
        if file_match:
            current_task["files"].append(file_match.group(1))

    # Don't forget last task
    if current_task:
        tasks.append(current_task)

    error = None
    if len(tasks) == 0:
        error = "No tasks found — plan must use '### Task N: Name' headers"

    return {
        "title": title,
        "goal": goal,
        "tasks": tasks,
        "error": error,
    }


def parse_plan_file(path: str) -> dict:
    """Parse a plan file from disk."""
    content = Path(path).read_text(encoding="utf-8")
    result = parse_plan(content)
    result["source_path"] = str(path)
    return result


def list_plans(directory: str) -> list[dict]:
    """List plan files in a directory with basic metadata.

    Returns list of {filename, path, title, goal, task_count}.
    """
    plans = []
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return plans

    for f in sorted(dir_path.glob("*.md")):
        try:
            content = f.read_text(encoding="utf-8")
            parsed = parse_plan(content)
            plans.append({
                "filename": f.name,
                "path": str(f),
                "title": parsed["title"],
                "goal": parsed["goal"],
                "task_count": len(parsed["tasks"]),
            })
        except Exception:
            plans.append({
                "filename": f.name,
                "path": str(f),
                "title": f.stem,
                "goal": "",
                "task_count": 0,
            })

    return plans
