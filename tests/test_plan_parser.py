# tests/test_plan_parser.py
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))


SAMPLE_PLAN = """# TTS Fix Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development

**Goal:** Fix Chatterbox Turbo producing silence in persistent processes.

**Architecture:** Subprocess-per-generation for long text.

**Tech Stack:** Python 3.11, MLX, Chatterbox Turbo

---

### Task 1: Create TTS Worker Script

**Files:**
- Create: `bin/tts_worker.py`
- Test: `tests/test_tts_worker.py`

- [ ] **Step 1: Write the failing test**
- [ ] **Step 2: Run test to verify it fails**
- [x] **Step 3: Write minimal implementation**
- [ ] **Step 4: Commit**

---

### Task 2: Add Subprocess Mode

**Files:**
- Modify: `core/voice_engine.py`

- [ ] **Step 1: Write test**
- [ ] **Step 2: Implement**
- [ ] **Step 3: Commit**

---

### Task 3: Wire Auto-route

- [ ] **Step 1: Test**
- [ ] **Step 2: Implement**
"""


def test_parse_plan_title():
    from plan_parser import parse_plan
    result = parse_plan(SAMPLE_PLAN)
    assert result["title"] == "TTS Fix Implementation Plan"


def test_parse_plan_goal():
    from plan_parser import parse_plan
    result = parse_plan(SAMPLE_PLAN)
    assert "silence" in result["goal"].lower()


def test_parse_plan_tasks():
    from plan_parser import parse_plan
    result = parse_plan(SAMPLE_PLAN)
    assert len(result["tasks"]) == 3
    assert result["tasks"][0]["title"] == "Create TTS Worker Script"
    assert result["tasks"][1]["title"] == "Add Subprocess Mode"


def test_parse_plan_steps():
    from plan_parser import parse_plan
    result = parse_plan(SAMPLE_PLAN)
    task1 = result["tasks"][0]
    assert len(task1["steps"]) == 4
    assert task1["steps"][0]["description"] == "Write the failing test"
    assert task1["steps"][0]["checked"] == False
    assert task1["steps"][2]["checked"] == True  # [x] marked


def test_parse_plan_files():
    from plan_parser import parse_plan
    result = parse_plan(SAMPLE_PLAN)
    task1 = result["tasks"][0]
    assert "bin/tts_worker.py" in str(task1["files"])


def test_parse_plan_from_file():
    from plan_parser import parse_plan_file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
        f.write(SAMPLE_PLAN)
        path = f.name

    try:
        result = parse_plan_file(path)
        assert result["title"] == "TTS Fix Implementation Plan"
        assert len(result["tasks"]) == 3
    finally:
        os.unlink(path)


def test_parse_empty_plan_returns_error():
    from plan_parser import parse_plan
    result = parse_plan("# Empty Plan\n\nNo tasks here.")
    assert len(result["tasks"]) == 0
    assert result["error"] is not None
