# tests/test_taskboard_subtasks.py
import json
import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))


def test_create_task_with_subtasks():
    import taskboard
    tmpdir = tempfile.mkdtemp()
    orig = taskboard.TASKBOARD_PATH
    taskboard.TASKBOARD_PATH = os.path.join(tmpdir, "taskboard.json")
    with open(taskboard.TASKBOARD_PATH, "w") as f:
        json.dump({"version": "1.0", "tasks": [], "last_updated": None}, f)

    try:
        subtasks = [
            {"description": "Write test", "checked": False, "step_number": 1},
            {"description": "Implement", "checked": False, "step_number": 2},
        ]
        task = taskboard.create_task("Test task", subtasks=subtasks, plan_ref="/tmp/plan.md")

        assert task["subtasks"] == subtasks
        assert task["plan_ref"] == "/tmp/plan.md"
        assert task["progress"] == 0.0
    finally:
        taskboard.TASKBOARD_PATH = orig
        shutil.rmtree(tmpdir)


def test_update_task_owner():
    import taskboard
    tmpdir = tempfile.mkdtemp()
    orig = taskboard.TASKBOARD_PATH
    taskboard.TASKBOARD_PATH = os.path.join(tmpdir, "taskboard.json")
    with open(taskboard.TASKBOARD_PATH, "w") as f:
        json.dump({"version": "1.0", "tasks": [], "last_updated": None}, f)

    try:
        task = taskboard.create_task("Test task")
        updated = taskboard.update_task(task["task_id"], owner="teammate-1")
        assert updated["owner"] == "teammate-1"
    finally:
        taskboard.TASKBOARD_PATH = orig
        shutil.rmtree(tmpdir)


def test_update_subtask_progress():
    import taskboard
    tmpdir = tempfile.mkdtemp()
    orig = taskboard.TASKBOARD_PATH
    taskboard.TASKBOARD_PATH = os.path.join(tmpdir, "taskboard.json")
    with open(taskboard.TASKBOARD_PATH, "w") as f:
        json.dump({"version": "1.0", "tasks": [], "last_updated": None}, f)

    try:
        subtasks = [
            {"description": "Step 1", "checked": False, "step_number": 1},
            {"description": "Step 2", "checked": False, "step_number": 2},
        ]
        task = taskboard.create_task("Test task", subtasks=subtasks)

        updated = taskboard.update_subtask(task["task_id"], step_index=0, checked=True)
        assert updated["subtasks"][0]["checked"] == True
        assert updated["subtasks"][1]["checked"] == False
        assert updated["progress"] == 0.5
    finally:
        taskboard.TASKBOARD_PATH = orig
        shutil.rmtree(tmpdir)
