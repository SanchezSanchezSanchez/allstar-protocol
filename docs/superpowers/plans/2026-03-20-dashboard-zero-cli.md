# CARNALLSTARS3X Dashboard Zero-CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the CARNALLSTARS3X dashboard the single command center — zero CLI needed for plan execution, agent management, file browsing, and code review.

**Architecture:** Three feature blocks added to the existing single-file dashboard (dashboard.html + dashboard_server.py). Build order: Block 3 (Agent Management primitives) → Block 2 (File Browser + Diff) → Block 1 (Plan Execution ties everything together). All backend is Python stdlib only. All frontend is vanilla JS in dashboard.html.

**Tech Stack:** Python 3.11 stdlib (http.server, json, fcntl, subprocess, pathlib, tempfile), vanilla HTML/CSS/JS, S3XUI design system

**Spec:** `docs/superpowers/specs/2026-03-20-dashboard-zero-cli-design.md`

**Execution:** Subagent-driven development. Fresh subagent per task, review between tasks. All tasks modify shared files (dashboard.html, dashboard_server.py) so they MUST run sequentially — no parallel execution. Each task commits independently so progress is recoverable.

**Launch:** From CARNALLSTARS3X dashboard — load this plan via LOAD PLAN, deploy teammate agents, monitor from Mission Board. If dashboard upgrades aren't yet available (chicken-and-egg), execute via `superpowers:subagent-driven-development` in Claude Code.

---

## BLOCK 3: Agent Management

### Task 1: Fix roster.py Atomic Writes

**Files:**
- Modify: `lib/roster.py:35-40`
- Test: `tests/test_roster_atomic.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_roster_atomic.py
import json
import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

def test_save_roster_atomic_write():
    """save_roster uses tempfile + os.replace, not direct open()."""
    import roster

    # Create temp dir with a roster file
    tmpdir = tempfile.mkdtemp()
    roster_path = os.path.join(tmpdir, "roster.json")
    with open(roster_path, "w") as f:
        json.dump({"agents": {}, "_meta": {"updated": ""}}, f)

    # Monkey-patch ROSTER_FILE
    orig = roster.ROSTER_FILE
    roster.ROSTER_FILE = roster_path

    try:
        data = roster.load_roster()
        data["agents"]["test-agent"] = {
            "cli_type": "test", "model": "test", "context_window": 100,
            "status": "online", "voice": "test", "pid": None,
            "last_seen": "", "role": "test"
        }
        roster.save_roster(data)

        # Verify file was written correctly
        with open(roster_path) as f:
            saved = json.load(f)
        assert "test-agent" in saved["agents"]
        assert saved["_meta"]["updated"] != ""
    finally:
        roster.ROSTER_FILE = orig
        shutil.rmtree(tmpdir)


def test_save_roster_survives_concurrent_read():
    """File is always valid JSON, even during write."""
    import roster

    tmpdir = tempfile.mkdtemp()
    roster_path = os.path.join(tmpdir, "roster.json")
    with open(roster_path, "w") as f:
        json.dump({"agents": {}, "_meta": {"updated": ""}}, f)

    orig = roster.ROSTER_FILE
    roster.ROSTER_FILE = roster_path

    try:
        data = roster.load_roster()
        roster.save_roster(data)

        # Read immediately after write — must be valid JSON
        with open(roster_path) as f:
            result = json.load(f)
        assert "agents" in result
    finally:
        roster.ROSTER_FILE = orig
        shutil.rmtree(tmpdir)
```

- [ ] **Step 2: Run test to verify current behavior**

Run: `cd /Users/sanchez3x/CODE/05_DEPLOYING/CARNALLSTAR3X && python3 -m pytest tests/test_roster_atomic.py -v`
Expected: Tests may pass (the current code works for non-concurrent cases) but we need to verify and then apply the fix.

- [ ] **Step 3: Apply atomic write + fcntl locking to save_roster**

Replace `lib/roster.py` lines 35-40:

```python
def save_roster(data: dict):
    """Save roster back to disk with atomic write + fcntl locking."""
    import fcntl
    import tempfile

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
```

- [ ] **Step 4: Run tests**

Run: `python3 -m pytest tests/test_roster_atomic.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add lib/roster.py tests/test_roster_atomic.py
git commit -m "fix: add atomic writes + fcntl locking to roster.py"
```

---

### Task 2: Health Endpoint + Health Bar UI

**Files:**
- Modify: `lib/dashboard_server.py` (add route in do_GET)
- Modify: `dashboard.html` (add health bar to weapon rack)

- [ ] **Step 1: Add /api/health endpoint**

In `lib/dashboard_server.py`, add to the `do_GET` if/elif chain (after the existing `/api/esco/status` route):

```python
elif path == "/api/health":
    self._handle_health()
```

Add the handler method:

```python
def _handle_health(self):
    """System health check — voice server, dashboard, ESCO."""
    import urllib.request

    # Voice server
    voice_status = "down"
    try:
        req = urllib.request.urlopen("http://127.0.0.1:5050/health", timeout=2)
        if req.status == 200:
            voice_status = "ok"
    except Exception:
        pass

    # ESCO
    esco_status = "inactive"
    esco_pid_file = PROTOCOL_ROOT / ".pids" / "esco.pid"
    if esco_pid_file.exists():
        try:
            pid = int(esco_pid_file.read_text().strip())
            os.kill(pid, 0)
            esco_status = "active"
        except (ValueError, ProcessLookupError, PermissionError):
            pass

    self._send_json({
        "voice": voice_status,
        "dashboard": "ok",
        "esco": esco_status,
    })
```

- [ ] **Step 2: Add health bar to weapon rack UI**

In `dashboard.html`, find the weapon rack div (line ~1646). Add health bar before the agent slots:

```html
<div class="health-bar" id="health-bar">
  <span class="health-dot" id="health-voice">VOICE</span>
  <span class="health-dot" id="health-dash">DASH</span>
  <span class="health-dot" id="health-esco">ESCO</span>
</div>
```

Add CSS (in the `<style>` section):

```css
.health-bar { display: flex; gap: 8px; padding: 4px 10px; border: 1px solid var(--s3x-border-hard); background: var(--s3x-base-deep); margin-right: 8px; align-items: center; flex-shrink: 0; }
.health-dot { font-size: 9px; color: var(--s3x-chrome-dim); font-family: 'Silkscreen', monospace; letter-spacing: 1px; }
.health-dot::before { content: '\25CF '; font-size: 10px; }
.health-dot.ok::before { color: var(--s3x-signal-go); }
.health-dot.fail::before { color: var(--s3x-signal-halt); }
```

Add JS function to poll health:

```javascript
async function pollHealth() {
  try {
    const h = await api('/api/health');
    document.getElementById('health-voice').className = 'health-dot ' + (h.voice === 'ok' ? 'ok' : 'fail');
    document.getElementById('health-dash').className = 'health-dot ok';
    document.getElementById('health-esco').className = 'health-dot ' + (h.esco === 'active' ? 'ok' : 'fail');
  } catch(e) {
    document.getElementById('health-voice').className = 'health-dot fail';
    document.getElementById('health-dash').className = 'health-dot fail';
  }
}
```

Call `pollHealth()` in `init()` and add to the polling interval (existing `startPolling()` function, line ~3338).

- [ ] **Step 3: Test manually**

Open `http://localhost:7777`, verify health dots show green/red correctly.

- [ ] **Step 4: Commit**

```bash
git add lib/dashboard_server.py dashboard.html
git commit -m "feat: add system health bar to weapon rack"
```

---

### Task 3: Bulk Deploy Endpoint + DEPLOY TEAM Button

**Files:**
- Modify: `lib/dashboard_server.py` (add POST route)
- Modify: `dashboard.html` (add button + handler)

- [ ] **Step 1: Add /api/deploy endpoint**

In `lib/dashboard_server.py`, add to `do_POST` chain:

```python
elif path == "/api/deploy":
    self._handle_bulk_deploy()
```

Handler:

```python
def _handle_bulk_deploy(self):
    """Bulk launch all offline agents with configured launchers."""
    roster_mod = _get_module("roster")
    launcher_mod = _get_module("cli_launcher")
    activity_mod = _get_module("activity_log")

    data = roster_mod.load_roster()
    agents = data.get("agents", {})

    launched = []
    failed = []

    for name, info in agents.items():
        if info.get("status") == "online" or info.get("role") == "team-lead":
            continue

        cli_type = info.get("cli_type", "")
        launcher_script = PROTOCOL_ROOT / "launchers" / f"launch_{cli_type}.sh"
        if not launcher_script.exists():
            continue

        result = launcher_mod.launch(cli_type, name, "Reporting for duty. Check inbox for tasks.")
        if "error" in result:
            failed.append({"agent": name, "reason": result["error"]})
            activity_mod.log_activity(name, "launch_failed", result["error"], level="error")
        else:
            launched.append(name)
            activity_mod.log_activity(name, "launched", f"Bulk deploy via dashboard")

    self._send_json({"ok": True, "launched": launched, "failed": failed})
```

- [ ] **Step 2: Add DEPLOY TEAM button to weapon rack**

In `dashboard.html`, add after the weapon slots container (inside the weapon rack div):

```html
<button class="session-btn" onclick="deployTeam()" style="background:var(--s3x-red-deep);color:#fff;border-color:var(--s3x-red);font-weight:bold;margin-left:auto">DEPLOY TEAM</button>
```

Add JS:

```javascript
async function deployTeam() {
  if (!confirm('Deploy all available agents?')) return;
  const result = await api('/api/deploy', { method: 'POST', body: {} });
  if (result.launched && result.launched.length > 0) {
    toast(result.launched.length + ' agents deployed', 'ok');
  } else {
    toast('No agents available to deploy', 'warn');
  }
  if (result.failed && result.failed.length > 0) {
    toast(result.failed.length + ' failed to launch', 'error');
  }
  loadRoster();
}
```

- [ ] **Step 3: Test manually**

Click DEPLOY TEAM with some agents offline. Verify they launch and roster updates.

- [ ] **Step 4: Commit**

```bash
git add lib/dashboard_server.py dashboard.html
git commit -m "feat: add DEPLOY TEAM bulk launch button"
```

---

### Task 4: Listener Management + AUTO Badges

**Files:**
- Modify: `lib/dashboard_server.py` (3 endpoints)
- Modify: `dashboard.html` (badges + toggle)

- [ ] **Step 1: Add listener endpoints**

In `lib/dashboard_server.py`, add to `do_POST` chain:

```python
elif path == "/api/listener/start":
    self._handle_listener_start()
elif path == "/api/listener/stop":
    self._handle_listener_stop()
```

Add to `do_GET` chain:

```python
elif path == "/api/listener/status":
    self._handle_listener_status()
```

Handlers:

```python
def _handle_listener_start(self):
    """Start auto-responder listener for an agent."""
    body = self._read_body()
    agent = body.get("agent")
    if not agent:
        self._send_error_json("agent required")
        return

    listener_script = PROTOCOL_ROOT / "bin" / "agent_listener.py"
    if not listener_script.exists():
        self._send_error_json("agent_listener.py not found")
        return

    pid_file = PIDS_DIR / f"listener_{agent}.pid"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, 0)
            self._send_json({"ok": True, "status": "already_running", "pid": pid})
            return
        except (ValueError, ProcessLookupError):
            pid_file.unlink(missing_ok=True)

    import subprocess
    proc = subprocess.Popen(
        [sys.executable, str(listener_script), agent, "--daemon"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pid_file.write_text(str(proc.pid))

    activity_mod = _get_module("activity_log")
    activity_mod.log_activity(agent, "listener_started", f"PID {proc.pid}")
    self._send_json({"ok": True, "status": "started", "pid": proc.pid})

def _handle_listener_stop(self):
    """Stop auto-responder listener for an agent."""
    body = self._read_body()
    agent = body.get("agent")
    if not agent:
        self._send_error_json("agent required")
        return

    pid_file = PIDS_DIR / f"listener_{agent}.pid"
    if not pid_file.exists():
        self._send_json({"ok": True, "status": "not_running"})
        return

    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, signal.SIGTERM)
        pid_file.unlink(missing_ok=True)

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity(agent, "listener_stopped", f"PID {pid}")
        self._send_json({"ok": True, "status": "stopped"})
    except (ValueError, ProcessLookupError):
        pid_file.unlink(missing_ok=True)
        self._send_json({"ok": True, "status": "already_dead"})

def _handle_listener_status(self):
    """Get listener status for all agents."""
    roster_mod = _get_module("roster")
    data = roster_mod.load_roster()

    statuses = {}
    for name in data.get("agents", {}):
        pid_file = PIDS_DIR / f"listener_{name}.pid"
        if pid_file.exists():
            try:
                pid = int(pid_file.read_text().strip())
                os.kill(pid, 0)
                statuses[name] = "running"
            except (ValueError, ProcessLookupError):
                statuses[name] = "stopped"
        else:
            statuses[name] = "stopped"

    self._send_json(statuses)
```

Add `import signal` at top of file if not present.

- [ ] **Step 2: Add AUTO badges to weapon slots**

In `dashboard.html`, modify `renderRoster()` (line ~2004). In the weapon slot HTML template, add after the context bar div:

```javascript
// Inside renderRoster(), after the ctx-bar div for each agent:
const listenerStatus = window._listenerStatuses || {};
const isListening = listenerStatus[name] === 'running';
const autoBadge = `<div class="auto-badge ${isListening ? 'on' : 'off'}" onclick="event.stopPropagation(); toggleListener('${name}')">${isListening ? 'AUTO \u25CF' : 'AUTO \u25CB'}</div>`;
```

Add CSS:

```css
.auto-badge { font-family: 'Silkscreen', monospace; font-size: 7px; padding: 1px 5px; border: 1px solid; letter-spacing: 0.5px; margin-top: 4px; display: inline-block; cursor: pointer; }
.auto-badge.on { color: var(--s3x-signal-go); border-color: var(--s3x-signal-go); }
.auto-badge.off { color: var(--s3x-chrome-muted); border-color: var(--s3x-chrome-muted); }
.auto-badge:hover { opacity: 0.8; }
```

Add JS:

```javascript
async function loadListenerStatus() {
  window._listenerStatuses = await api('/api/listener/status');
}

async function toggleListener(agent) {
  const statuses = window._listenerStatuses || {};
  const running = statuses[agent] === 'running';
  if (running) {
    await api('/api/listener/stop', { method: 'POST', body: { agent } });
    toast(agent + ' listener stopped', 'warn');
  } else {
    await api('/api/listener/start', { method: 'POST', body: { agent } });
    toast(agent + ' listener started', 'ok');
  }
  await loadListenerStatus();
  renderRoster();
}
```

Call `loadListenerStatus()` in `init()` and in the polling loop.

- [ ] **Step 3: Test manually**

Click AUTO badge on an agent. Verify it toggles green/grey and the listener process starts/stops.

- [ ] **Step 4: Commit**

```bash
git add lib/dashboard_server.py dashboard.html
git commit -m "feat: add auto-responder listener management with AUTO badges"
```

---

### Task 5: Register/Deregister Endpoints + UI

**Files:**
- Modify: `lib/dashboard_server.py` (2 endpoints)
- Modify: `dashboard.html` (add agent button + deregister in modal)

- [ ] **Step 1: Add register/deregister endpoints**

In `lib/dashboard_server.py`, add to `do_POST` chain:

```python
elif path == "/api/agents/register":
    self._handle_agent_register()
elif path == "/api/agents/deregister":
    self._handle_agent_deregister()
```

Handlers:

```python
def _handle_agent_register(self):
    body = self._read_body()
    name = body.get("name", "").strip()
    if not name:
        self._send_error_json("name required")
        return

    roster_mod = _get_module("roster")
    roster_mod.register(
        name=name,
        cli_type=body.get("cli_type", "unknown"),
        model=body.get("model", "unknown"),
        context_window=int(body.get("context_window", 200000)),
        voice=body.get("voice", "unassigned"),
        role=body.get("role", "independent"),
    )

    activity_mod = _get_module("activity_log")
    activity_mod.log_activity("dashboard", "agent_registered", f"Registered {name}")
    self._send_json({"ok": True, "agent": name})

def _handle_agent_deregister(self):
    body = self._read_body()
    name = body.get("name", "").strip()
    if not name:
        self._send_error_json("name required")
        return

    roster_mod = _get_module("roster")
    data = roster_mod.load_roster()
    agent = data.get("agents", {}).get(name)
    if not agent:
        self._send_error_json(f"Agent '{name}' not found")
        return
    if agent.get("status") == "online":
        self._send_error_json(f"Agent '{name}' is online — shut down first")
        return

    roster_mod.deregister(name)

    activity_mod = _get_module("activity_log")
    activity_mod.log_activity("dashboard", "agent_deregistered", f"Removed {name}")
    self._send_json({"ok": True, "agent": name})
```

- [ ] **Step 2: Add "ADD AGENT" button to weapon rack**

In `dashboard.html`, add next to DEPLOY TEAM button:

```html
<button class="session-btn" onclick="addAgentPrompt()">+ ADD</button>
```

Add JS:

```javascript
function addAgentPrompt() {
  const name = prompt('Agent name (e.g. teammate-5):');
  if (!name) return;
  const cli = prompt('CLI type (claude-code, gemini, qwen, vibe, codex, ollama, opencode):', 'claude-code');
  if (!cli) return;
  const voice = prompt('Voice name:', 'unassigned');

  api('/api/agents/register', {
    method: 'POST',
    body: { name, cli_type: cli, voice: voice || 'unassigned', role: 'teammate' }
  }).then(() => {
    toast('Agent ' + name + ' registered');
    loadRoster();
  });
}
```

- [ ] **Step 3: Add DEREGISTER button to agent modal**

In the agent modal's Configure tab section (inside `openModal()` around line 3003), add a deregister button at the bottom of the configure form:

```javascript
// Add to the configure tab HTML, after the save button:
const deregBtn = `<button onclick="deregisterAgent('${name}')" style="background:none;border:1px solid var(--s3x-signal-halt);color:var(--s3x-signal-halt);font-size:9px;padding:4px 10px;cursor:pointer;margin-top:8px">DEREGISTER</button>`;
```

Add JS:

```javascript
async function deregisterAgent(name) {
  if (!confirm('Deregister ' + name + '? This removes them from the roster.')) return;
  const result = await api('/api/agents/deregister', { method: 'POST', body: { name } });
  if (result.ok) {
    toast(name + ' deregistered', 'warn');
    closeModal();
    loadRoster();
  } else {
    toast(result.error || 'Failed', 'error');
  }
}
```

- [ ] **Step 4: Test manually**

Add a test agent, verify it appears in roster. Deregister it, verify it disappears.

- [ ] **Step 5: Commit**

```bash
git add lib/dashboard_server.py dashboard.html
git commit -m "feat: add agent register/deregister from dashboard"
```

---

## BLOCK 2: File Browser + Diff Viewer

### Task 6: File List + Read Endpoints

**Files:**
- Modify: `lib/dashboard_server.py`
- Test: `tests/test_file_endpoints.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_file_endpoints.py
import json
import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))


def test_list_directory():
    """File listing returns dirs and files with metadata."""
    # We'll test the function directly since it's simpler than HTTP
    tmpdir = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmpdir, "subdir"))
    with open(os.path.join(tmpdir, "test.py"), "w") as f:
        f.write("print('hello')\n")
    with open(os.path.join(tmpdir, ".DS_Store"), "w") as f:
        f.write("")

    from file_browser import list_directory, set_allowed_roots
    set_allowed_roots([tmpdir])

    result = list_directory(tmpdir, depth=1)
    names = [e["name"] for e in result]

    assert "subdir" in names
    assert "test.py" in names
    assert ".DS_Store" not in names  # filtered

    shutil.rmtree(tmpdir)


def test_read_file():
    """File read returns content with line count."""
    tmpdir = tempfile.mkdtemp()
    filepath = os.path.join(tmpdir, "test.txt")
    with open(filepath, "w") as f:
        f.write("line1\nline2\nline3\n")

    from file_browser import read_file, set_allowed_roots
    set_allowed_roots([tmpdir])

    result = read_file(filepath)
    assert result["lines"] == 3
    assert "line1" in result["content"]

    shutil.rmtree(tmpdir)


def test_read_file_rejects_outside_roots():
    """File read rejects paths outside allowed roots."""
    from file_browser import read_file, set_allowed_roots
    set_allowed_roots(["/tmp/allowed_test_dir_xyz"])

    try:
        read_file("/etc/passwd")
        assert False, "Should have raised"
    except ValueError as e:
        assert "outside allowed" in str(e).lower()


def test_read_file_rejects_binary():
    """File read rejects binary files."""
    tmpdir = tempfile.mkdtemp()
    filepath = os.path.join(tmpdir, "binary.bin")
    with open(filepath, "wb") as f:
        f.write(b'\x00\x01\x02\x03' * 100)

    from file_browser import read_file, set_allowed_roots
    set_allowed_roots([tmpdir])

    try:
        read_file(filepath)
        assert False, "Should have raised"
    except ValueError as e:
        assert "binary" in str(e).lower()

    shutil.rmtree(tmpdir)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_file_endpoints.py -v`
Expected: FAIL — `file_browser` module doesn't exist

- [ ] **Step 3: Create lib/file_browser.py**

```python
# lib/file_browser.py
"""File browser for CARNALLSTARS3X dashboard.

Provides directory listing and file reading with security validation.
All paths must be within configured allowed roots.
"""

import os
import json
from pathlib import Path
from typing import Optional

_allowed_roots: list[str] = []

IGNORE_PATTERNS = {
    ".git", "node_modules", "__pycache__", ".DS_Store",
    ".pyc", ".pyo", ".egg-info", ".tox", ".venv", "venv",
}

MAX_FILE_SIZE = 100 * 1024  # 100KB
MAX_DEPTH = 3


def set_allowed_roots(roots: list[str]):
    """Set the allowed root directories for file browsing."""
    global _allowed_roots
    _allowed_roots = [str(Path(r).resolve()) for r in roots]


def add_allowed_root(root: str):
    """Add an additional allowed root."""
    resolved = str(Path(root).resolve())
    if resolved not in _allowed_roots:
        _allowed_roots.append(resolved)


def _validate_path(path: str) -> Path:
    """Validate that a path is within allowed roots. Uses is_relative_to (Python 3.9+)."""
    resolved = Path(path).resolve()
    for root in _allowed_roots:
        if resolved.is_relative_to(Path(root)):
            return resolved
    raise ValueError(f"Path outside allowed roots: {path}")


def list_directory(path: str, depth: int = 1) -> list[dict]:
    """List directory contents with metadata.

    Returns list of {name, type, size, modified} dicts.
    Filters out ignored patterns. Max depth 3.
    """
    resolved = _validate_path(path)
    if not resolved.is_dir():
        raise ValueError(f"Not a directory: {path}")

    depth = min(depth, MAX_DEPTH)
    entries = []

    try:
        for item in sorted(resolved.iterdir()):
            if item.name in IGNORE_PATTERNS:
                continue
            if item.name.startswith(".") and item.name != ".claude":
                continue

            entry = {
                "name": item.name,
                "type": "dir" if item.is_dir() else "file",
                "path": str(item),
            }

            if item.is_file():
                try:
                    stat = item.stat()
                    entry["size"] = stat.st_size
                    entry["modified"] = stat.st_mtime
                except OSError:
                    entry["size"] = 0
                    entry["modified"] = 0

            entries.append(entry)
    except PermissionError:
        pass

    return entries


def read_file(path: str) -> dict:
    """Read file contents with validation.

    Returns {content, size, lines}.
    Rejects binary files and files over 100KB.
    """
    resolved = _validate_path(path)
    if not resolved.is_file():
        raise ValueError(f"Not a file: {path}")

    size = resolved.stat().st_size
    if size > MAX_FILE_SIZE:
        raise ValueError(f"File too large: {size} bytes (max {MAX_FILE_SIZE})")

    # Binary check: read first 512 bytes
    with open(resolved, "rb") as f:
        header = f.read(512)
    if b'\x00' in header:
        raise ValueError("Binary file — cannot display")

    # Read as text
    with open(resolved, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    lines = content.count("\n")

    return {
        "content": content,
        "size": size,
        "lines": lines,
    }
```

- [ ] **Step 4: Run tests**

Run: `python3 -m pytest tests/test_file_endpoints.py -v`
Expected: PASS

- [ ] **Step 5: Wire endpoints into dashboard_server.py**

Add to `do_GET` chain:

```python
elif path == "/api/files/list":
    self._handle_files_list()
elif path == "/api/files/read":
    self._handle_files_read()
```

Handlers:

```python
def _handle_files_list(self):
    _, params = self._parse_path()
    req_path = params.get("path", [str(PROTOCOL_ROOT)])[0]
    depth = int(params.get("depth", ["1"])[0])

    from file_browser import list_directory
    try:
        entries = list_directory(req_path, depth=depth)
        self._send_json({"ok": True, "entries": entries, "path": req_path})
    except ValueError as e:
        self._send_error_json(str(e))

def _handle_files_read(self):
    _, params = self._parse_path()
    req_path = params.get("path", [""])[0]
    if not req_path:
        self._send_error_json("path required")
        return

    from file_browser import read_file
    try:
        result = read_file(req_path)
        self._send_json({"ok": True, **result})
    except ValueError as e:
        self._send_error_json(str(e))
```

In the server startup (or init), set allowed roots:

```python
# After PROTOCOL_ROOT is defined:
from file_browser import set_allowed_roots
set_allowed_roots([str(PROTOCOL_ROOT)])
```

- [ ] **Step 6: Commit**

```bash
git add lib/file_browser.py lib/dashboard_server.py tests/test_file_endpoints.py
git commit -m "feat: add file browser API endpoints with security validation"
```

---

### Task 7: Git Diff Endpoint

**Files:**
- Modify: `lib/dashboard_server.py`

- [ ] **Step 1: Add /api/git/diff endpoint**

Add to `do_GET` chain:

```python
elif path == "/api/git/diff":
    self._handle_git_diff()
```

Handler:

```python
def _handle_git_diff(self):
    """Get git diff for a specific file."""
    _, params = self._parse_path()
    file_path = params.get("file", [""])[0]
    if not file_path:
        self._send_error_json("file parameter required")
        return

    # Validate file is within allowed roots
    from file_browser import _validate_path
    try:
        resolved = _validate_path(file_path)
    except ValueError as e:
        self._send_error_json(str(e))
        return

    # Find the git root for this file
    git_root = resolved.parent
    while git_root != git_root.parent:
        if (git_root / ".git").exists():
            break
        git_root = git_root.parent
    else:
        self._send_error_json("Not in a git repository")
        return

    # Get relative path from git root
    try:
        rel_path = str(resolved.relative_to(git_root))
    except ValueError:
        self._send_error_json("File not relative to git root")
        return

    import subprocess
    try:
        result = subprocess.run(
            ["git", "diff", "--", rel_path],
            cwd=str(git_root),
            capture_output=True, text=True, timeout=10,
        )
        diff_text = result.stdout
        additions = diff_text.count("\n+") - diff_text.count("\n+++")
        deletions = diff_text.count("\n-") - diff_text.count("\n---")
        self._send_json({
            "ok": True,
            "diff_text": diff_text,
            "additions": max(0, additions),
            "deletions": max(0, deletions),
        })
    except subprocess.TimeoutExpired:
        self._send_error_json("Git diff timed out")
    except Exception as e:
        self._send_error_json(str(e))
```

- [ ] **Step 2: Test manually**

```bash
curl -s http://localhost:7777/api/git/diff?file=/Users/sanchez3x/CODE/05_DEPLOYING/CARNALLSTAR3X/lib/roster.py | python3 -m json.tool | head -20
```

- [ ] **Step 3: Commit**

```bash
git add lib/dashboard_server.py
git commit -m "feat: add git diff API endpoint"
```

---

### Task 8: FILES Panel UI

**Files:**
- Modify: `dashboard.html` (HTML + CSS + JS)

- [ ] **Step 1: Add FILES button to top bar**

In session buttons area (line ~1637), add:

```html
<button class="session-btn" onclick="toggleFilesPanel()">FILES</button>
```

- [ ] **Step 2: Add Files panel HTML**

Add after the Intel Stream panel div (before the closing `</div>` of the main layout):

```html
<div class="files-panel" id="files-panel" style="display:none">
  <div class="files-panel-header">
    <div class="tab-bar">
      <div class="files-tab active" data-tab="files" onclick="switchFilesTab('files')">FILES</div>
      <div class="files-tab" data-tab="git" onclick="switchFilesTab('git')">GIT</div>
      <div class="files-tab" data-tab="diff" onclick="switchFilesTab('diff')">DIFF</div>
    </div>
    <button class="panel-collapse-btn" onclick="toggleFilesPanel()">&#10005;</button>
  </div>
  <div class="files-breadcrumb" id="files-breadcrumb"></div>
  <div class="files-content" id="files-content"></div>
</div>
```

- [ ] **Step 3: Add CSS**

```css
.files-panel { position: absolute; top: 0; right: 0; bottom: 0; width: 350px; background: var(--s3x-base-primary); border-left: 2px solid var(--s3x-purple); z-index: 10; display: flex; flex-direction: column; overflow: hidden; }
.files-panel-header { display: flex; align-items: center; border-bottom: 1px solid var(--s3x-border-hard); background: var(--s3x-base-deep); }
.files-panel-header .tab-bar { display: flex; flex: 1; }
.files-tab { padding: 8px 14px; font-family: 'Silkscreen', monospace; font-size: 9px; color: var(--s3x-chrome-dim); cursor: pointer; letter-spacing: 1px; border-bottom: 2px solid transparent; }
.files-tab.active { color: var(--s3x-purple); border-bottom-color: var(--s3x-purple); }
.files-breadcrumb { padding: 5px 10px; background: var(--s3x-base-deep); border-bottom: 1px solid var(--s3x-border-hard); font-size: 9px; color: var(--s3x-text-muted); }
.files-breadcrumb span { cursor: pointer; color: var(--s3x-chrome-mid); }
.files-breadcrumb span:hover { color: var(--s3x-purple); }
.files-content { flex: 1; overflow-y: auto; padding: 8px; }

.file-entry { font-size: 10px; padding: 3px 0; cursor: pointer; display: flex; align-items: center; gap: 4px; }
.file-entry:hover { color: var(--s3x-purple); }
.file-entry .mod-indicator { color: var(--s3x-signal-caution); font-size: 9px; }
.file-entry .change-stats { color: var(--s3x-text-muted); font-size: 8px; margin-left: 4px; }

.file-viewer { background: var(--s3x-base-deep); border: 1px solid var(--s3x-border-hard); padding: 8px; margin-top: 8px; font-size: 10px; line-height: 1.6; white-space: pre-wrap; word-break: break-all; max-height: 300px; overflow-y: auto; color: var(--s3x-chrome-mid); }

.diff-line-add { background: rgba(51,187,85,0.06); color: #44cc55; }
.diff-line-del { background: rgba(204,34,51,0.06); color: #cc4444; }
.diff-line-hunk { color: var(--s3x-text-muted); font-size: 9px; border-top: 1px solid var(--s3x-border-soft); padding-top: 4px; margin-top: 4px; }

.git-commit { padding: 4px 0; border-bottom: 1px solid var(--s3x-border-soft); font-size: 10px; }
.git-hash { color: var(--s3x-gold); font-size: 9px; }
.git-time { color: var(--s3x-text-muted); font-size: 8px; float: right; }
```

- [ ] **Step 4: Add JS for file browsing**

```javascript
let _filesCurrentPath = '';
let _filesCurrentTab = 'files';

function toggleFilesPanel() {
  const panel = document.getElementById('files-panel');
  if (panel.style.display === 'none') {
    panel.style.display = 'flex';
    if (!_filesCurrentPath) {
      _filesCurrentPath = ''; // Will use server default (PROTOCOL_ROOT)
      loadFilesList();
    }
  } else {
    panel.style.display = 'none';
  }
}

function switchFilesTab(tab) {
  _filesCurrentTab = tab;
  document.querySelectorAll('.files-tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tab));
  if (tab === 'files') loadFilesList();
  else if (tab === 'git') loadGitStatus();
  else if (tab === 'diff') {} // loaded when clicking a file
}

async function loadFilesList(path) {
  if (path) _filesCurrentPath = path;
  const url = '/api/files/list' + (_filesCurrentPath ? '?path=' + encodeURIComponent(_filesCurrentPath) : '');
  const result = await api(url);
  if (!result.ok) { toast(result.error, 'error'); return; }

  // Breadcrumb — use data-path attributes to avoid XSS from directory names
  const parts = (result.path || '').split('/').filter(Boolean);
  let crumb = '';
  const crumbHtml = parts.map((p, i) => {
    crumb += '/' + p;
    return `<span data-path="${esc(crumb)}" onclick="loadFilesList(this.dataset.path)">${esc(p)}</span>`;
  }).join(' / ');
  document.getElementById('files-breadcrumb').innerHTML = crumbHtml;

  // Entries — use data-path attributes for safe click handling
  let html = '';
  if (_filesCurrentPath) {
    const parent = _filesCurrentPath.split('/').slice(0, -1).join('/') || '/';
    html += `<div class="file-entry" data-path="${esc(parent)}" onclick="loadFilesList(this.dataset.path)">📁 <span style="color:var(--s3x-chrome-dim)">..</span></div>`;
  }
  for (const e of result.entries) {
    if (e.type === 'dir') {
      html += `<div class="file-entry" data-path="${esc(e.path)}" onclick="loadFilesList(this.dataset.path)">📁 <span style="color:var(--s3x-chrome-mid)">${esc(e.name)}/</span></div>`;
    } else {
      html += `<div class="file-entry" data-path="${esc(e.path)}" onclick="loadFileContent(this.dataset.path)"><span style="color:var(--s3x-text-primary)">${esc(e.name)}</span></div>`;
    }
  }
  document.getElementById('files-content').innerHTML = html;
}

async function loadFileContent(path) {
  const result = await api('/api/files/read?path=' + encodeURIComponent(path));
  if (!result.ok) { toast(result.error, 'error'); return; }

  const name = path.split('/').pop();
  document.getElementById('files-content').innerHTML +=
    `<div class="file-viewer"><div style="color:var(--s3x-purple);margin-bottom:4px;font-weight:bold">${name} (${result.lines} lines)</div>${esc(result.content)}</div>`;
}

async function loadGitStatus() {
  // Note: /api/git/status returns {branch, changes: ["M file.py", ...]}
  // Note: /api/git/log returns bare array [{hash, message}, ...]
  const [status, commits] = await Promise.all([
    api('/api/git/status'),
    api('/api/git/log'),
  ]);

  const changes = status.changes || [];
  let html = `<div style="margin-bottom:10px"><span style="color:var(--s3x-purple)">⎇ ${esc(status.branch || 'unknown')}</span> <span style="color:var(--s3x-chrome-dim)">${changes.length} changed</span></div>`;

  html += `<div style="color:var(--s3x-chrome-dim);font-family:'Silkscreen',monospace;font-size:8px;letter-spacing:1px;margin-bottom:6px">RECENT COMMITS</div>`;
  for (const c of (commits || []).slice(0, 8)) {
    html += `<div class="git-commit"><span class="git-hash">${esc(c.hash || '').slice(0,7)}</span> ${esc(c.message || '')}</div>`;
  }

  html += `<div style="color:var(--s3x-chrome-dim);font-family:'Silkscreen',monospace;font-size:8px;letter-spacing:1px;margin:12px 0 6px">CHANGED FILES</div>`;
  for (const raw of changes) {
    // Raw format: "M lib/roster.py" — parse indicator and path
    const indicator = raw.slice(0, 2).trim();
    const filePath = raw.slice(3).trim();
    html += `<div class="file-entry" onclick="loadDiff('${esc(filePath)}')"><span class="mod-indicator">${esc(indicator)}</span> <span style="color:var(--s3x-text-primary)">${esc(filePath)}</span></div>`;
  }

  document.getElementById('files-content').innerHTML = html;
}

async function loadDiff(filePath) {
  switchFilesTab('diff');
  const result = await api('/api/git/diff?file=' + encodeURIComponent(filePath));
  if (!result.ok) { toast(result.error, 'error'); return; }

  const name = filePath.split('/').pop();
  let html = `<div style="padding:6px;border-bottom:1px solid var(--s3x-border-hard);font-size:9px;color:var(--s3x-chrome-dim)">${esc(name)} · +${result.additions} -${result.deletions}</div>`;

  const lines = (result.diff_text || '').split('\n');
  for (const line of lines) {
    if (line.startsWith('@@')) {
      html += `<div class="diff-line-hunk">${esc(line)}</div>`;
    } else if (line.startsWith('+') && !line.startsWith('+++')) {
      html += `<div class="diff-line-add">${esc(line)}</div>`;
    } else if (line.startsWith('-') && !line.startsWith('---')) {
      html += `<div class="diff-line-del">${esc(line)}</div>`;
    } else {
      html += `<div style="color:var(--s3x-chrome-dim);font-size:10px">${esc(line)}</div>`;
    }
  }

  document.getElementById('files-content').innerHTML = html;
}
```

- [ ] **Step 5: Test manually**

Click FILES in top bar. Browse directories. Click a file to view content. Switch to GIT tab. Click a changed file to see diff.

- [ ] **Step 6: Commit**

```bash
git add dashboard.html
git commit -m "feat: add file browser + git diff viewer panel"
```

---

## BLOCK 1: Plan Execution Flow

### Task 9: Plan Parser

**Files:**
- Create: `lib/plan_parser.py`
- Test: `tests/test_plan_parser.py`

- [ ] **Step 1: Write failing test**

```python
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
```

- [ ] **Step 2: Run test**

Run: `python3 -m pytest tests/test_plan_parser.py -v`
Expected: FAIL — module doesn't exist

- [ ] **Step 3: Create lib/plan_parser.py**

```python
# lib/plan_parser.py
"""Parse superpowers plan documents into structured task data."""

import re
from pathlib import Path
from typing import Optional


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
    task_pattern = re.compile(r'^### Task (\d+):\s*(.+)$')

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
```

- [ ] **Step 4: Run tests**

Run: `python3 -m pytest tests/test_plan_parser.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add lib/plan_parser.py tests/test_plan_parser.py
git commit -m "feat: add plan parser for markdown plan documents"
```

---

### Task 10: Extend Taskboard Schema

**Files:**
- Modify: `lib/taskboard.py`
- Test: `tests/test_taskboard_subtasks.py`

- [ ] **Step 1: Write failing test**

```python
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
    orig = taskboard.TASKBOARD_FILE
    taskboard.TASKBOARD_FILE = os.path.join(tmpdir, "taskboard.json")
    with open(taskboard.TASKBOARD_FILE, "w") as f:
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
        taskboard.TASKBOARD_FILE = orig
        shutil.rmtree(tmpdir)


def test_update_task_owner():
    import taskboard
    tmpdir = tempfile.mkdtemp()
    orig = taskboard.TASKBOARD_FILE
    taskboard.TASKBOARD_FILE = os.path.join(tmpdir, "taskboard.json")
    with open(taskboard.TASKBOARD_FILE, "w") as f:
        json.dump({"version": "1.0", "tasks": [], "last_updated": None}, f)

    try:
        task = taskboard.create_task("Test task")
        updated = taskboard.update_task(task["task_id"], owner="teammate-1")
        assert updated["owner"] == "teammate-1"
    finally:
        taskboard.TASKBOARD_FILE = orig
        shutil.rmtree(tmpdir)


def test_update_subtask_progress():
    import taskboard
    tmpdir = tempfile.mkdtemp()
    orig = taskboard.TASKBOARD_FILE
    taskboard.TASKBOARD_FILE = os.path.join(tmpdir, "taskboard.json")
    with open(taskboard.TASKBOARD_FILE, "w") as f:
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
        taskboard.TASKBOARD_FILE = orig
        shutil.rmtree(tmpdir)
```

- [ ] **Step 2: Run test**

Run: `python3 -m pytest tests/test_taskboard_subtasks.py -v`
Expected: FAIL — create_task doesn't accept subtasks

- [ ] **Step 3: Extend taskboard.py**

In `lib/taskboard.py`:

Modify `create_task()` signature at line ~141 to add new params:

```python
def create_task(title, description="", priority="medium", owner="", dependencies=None, subtasks=None, plan_ref=""):
```

In the task dict construction (line ~158-169), add these three fields after `"output_ref"`:

```python
        "output_ref": "",
        "subtasks": subtasks or [],
        "plan_ref": plan_ref,
        "progress": 0.0,
        "created_at": _now_iso(),
```

Add `update_subtask()` function after `update_task()`:

```python
def update_subtask(task_id, step_index, checked):
    """Update a subtask step's completion status.

    Returns updated task dict with recalculated progress.
    """
    with locked_taskboard() as (data, save):
        task = None
        for t in data["tasks"]:
            if t["task_id"] == int(task_id):
                task = t
                break
        if not task:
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

        save(data)
        return task
```

Also verify `update_task()` actually uses the `owner` parameter — if the existing code at line ~178 doesn't apply it, add:

```python
if owner is not None:
    task["owner"] = owner.strip()
```

- [ ] **Step 4: Run tests**

Run: `python3 -m pytest tests/test_taskboard_subtasks.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add lib/taskboard.py tests/test_taskboard_subtasks.py
git commit -m "feat: extend taskboard with subtasks, plan_ref, and progress tracking"
```

---

### Task 11: Plan API Endpoints

**Files:**
- Modify: `lib/dashboard_server.py`

- [ ] **Step 1: Add plan endpoints**

Add to `do_GET` chain:

```python
elif path == "/api/plan/list":
    self._handle_plan_list()
```

Add to `do_POST` chain:

```python
elif path == "/api/plan/load":
    self._handle_plan_load()
elif path == "/api/plan/deploy":
    self._handle_plan_deploy()
elif path == "/api/task/progress":
    self._handle_task_progress()
elif path == "/api/task/review":
    self._handle_task_review()
```

Handlers:

```python
def _handle_plan_list(self):
    """List available plan documents."""
    _, params = self._parse_path()
    plan_dir = params.get("dir", [str(PROTOCOL_ROOT / "docs" / "superpowers" / "plans")])[0]

    from plan_parser import list_plans
    plans = list_plans(plan_dir)
    self._send_json({"ok": True, "plans": plans, "directory": plan_dir})

def _handle_plan_load(self):
    """Parse a plan and create taskboard entries."""
    body = self._read_body()
    path = body.get("path", "")
    if not path:
        self._send_error_json("path required")
        return

    # Validate path is a .md file and exists
    plan_path = Path(path)
    if not plan_path.exists():
        self._send_error_json(f"Plan file not found: {path}")
        return
    if plan_path.suffix != ".md":
        self._send_error_json("Plan must be a .md file")
        return

    # Validate path is within allowed plan directories
    from file_browser import _validate_path
    try:
        _validate_path(path)
    except ValueError:
        self._send_error_json(f"Plan path outside allowed directories: {path}")
        return

    from plan_parser import parse_plan_file
    from file_browser import add_allowed_root

    try:
        parsed = parse_plan_file(path)
    except Exception as e:
        self._send_error_json(f"Failed to parse plan: {e}")
        return

    if parsed.get("error"):
        self._send_error_json(parsed["error"])
        return

    # Add plan's directory to allowed roots for file browsing
    plan_dir = str(Path(path).parent)
    add_allowed_root(plan_dir)

    # Create taskboard entries
    taskboard = _get_module("taskboard")
    activity_mod = _get_module("activity_log")
    task_ids = []

    for t in parsed["tasks"]:
        task = taskboard.create_task(
            title=f"Task {t['task_number']}: {t['title']}",
            description=f"From plan: {parsed['title']}",
            priority="high",
            subtasks=t["steps"],
            plan_ref=path,
        )
        task_ids.append(task["task_id"])

    activity_mod.log_activity(
        "dashboard", "plan_loaded",
        f"Plan '{parsed['title']}' loaded — {len(task_ids)} tasks created"
    )

    self._send_json({
        "ok": True,
        "task_ids": task_ids,
        "plan": {
            "title": parsed["title"],
            "goal": parsed["goal"],
            "task_count": len(parsed["tasks"]),
        }
    })

def _handle_plan_deploy(self):
    """Deploy agents for plan tasks."""
    body = self._read_body()
    task_ids = body.get("task_ids", [])
    assignments = body.get("agent_assignments", {})

    if not task_ids:
        self._send_error_json("task_ids required")
        return

    taskboard_mod = _get_module("taskboard")
    roster_mod = _get_module("roster")
    launcher_mod = _get_module("cli_launcher")
    bus_mod = _get_module("message_bus")
    activity_mod = _get_module("activity_log")

    # Get online agents (excluding lead)
    roster_data = roster_mod.load_roster()
    available = [
        name for name, info in roster_data.get("agents", {}).items()
        if info.get("status") == "online" and info.get("role") != "team-lead"
    ]

    deployed = []
    failed = []

    for i, tid in enumerate(task_ids):
        # Get agent assignment (explicit or round-robin)
        agent = assignments.get(str(tid))
        if not agent and available:
            agent = available[i % len(available)]

        if not agent:
            failed.append({"task_id": tid, "reason": "No available agents"})
            continue

        # Update task owner
        try:
            task = taskboard_mod.update_task(int(tid), owner=agent, status="in_progress")
        except ValueError as e:
            failed.append({"task_id": tid, "reason": str(e)})
            continue

        # Get agent CLI type
        agent_info = roster_data.get("agents", {}).get(agent, {})
        cli_type = agent_info.get("cli_type", "claude-code")

        # Send task to agent inbox
        bus_mod.send_message(
            from_agent="claude-lead",
            to_agent=agent,
            msg_type="task",
            subject=task["title"],
            body=f"Execute this task from the plan.\n\nPlan: {task.get('plan_ref', '')}\n\nSteps:\n" +
                 "\n".join(f"- [ ] {s['description']}" for s in task.get("subtasks", [])),
        )

        # Launch agent if not already running
        launcher_script = PROTOCOL_ROOT / "launchers" / f"launch_{cli_type}.sh"
        if launcher_script.exists():
            result = launcher_mod.launch(cli_type, agent, task["title"])
            if "error" not in result:
                deployed.append({"task_id": tid, "agent": agent, "status": "launched"})
                activity_mod.log_activity(agent, "deployed_for_task", f"Task [{tid}]: {task['title']}")
            else:
                deployed.append({"task_id": tid, "agent": agent, "status": "inbox_only"})
        else:
            deployed.append({"task_id": tid, "agent": agent, "status": "inbox_only"})

    self._send_json({"ok": True, "deployed": deployed, "failed": failed})

def _handle_task_progress(self):
    """Update a subtask step's completion status."""
    body = self._read_body()
    task_id = body.get("task_id")
    step_index = body.get("step_index")
    checked = body.get("checked", True)

    if task_id is None or step_index is None:
        self._send_error_json("task_id and step_index required")
        return

    taskboard = _get_module("taskboard")
    try:
        task = taskboard.update_subtask(int(task_id), int(step_index), bool(checked))
        self._send_json({"ok": True, "task": task})
    except ValueError as e:
        self._send_error_json(str(e))

def _handle_task_review(self):
    """Review a completed task — approve, reject, or request changes."""
    body = self._read_body()
    task_id = body.get("task_id")
    action = body.get("action")  # approve, reject, request_changes
    feedback = body.get("feedback", "")

    if not task_id or not action:
        self._send_error_json("task_id and action required")
        return

    taskboard_mod = _get_module("taskboard")
    bus_mod = _get_module("message_bus")
    activity_mod = _get_module("activity_log")

    try:
        task = None
        with taskboard_mod.locked_taskboard(readonly=True) as (data, _):
            for t in data["tasks"]:
                if t["task_id"] == int(task_id):
                    task = t
                    break

        if not task:
            self._send_error_json(f"Task {task_id} not found")
            return

        agent = task.get("owner", "")

        if action == "reject":
            taskboard_mod.update_task(int(task_id), status="pending")
            if agent:
                bus_mod.send_message("claude-lead", agent, "feedback",
                    f"Task [{task_id}] REJECTED", feedback or "Please redo this task.")
        elif action == "request_changes":
            taskboard_mod.update_task(int(task_id), status="in_progress")
            if agent:
                bus_mod.send_message("claude-lead", agent, "feedback",
                    f"Task [{task_id}] needs changes", feedback or "Please address the feedback.")
        elif action == "approve":
            # Task stays completed
            if agent:
                bus_mod.send_message("claude-lead", agent, "feedback",
                    f"Task [{task_id}] APPROVED", feedback or "Good work.")

        activity_mod.log_activity("claude-lead", f"task_{action}",
            f"Task [{task_id}]: {task['title']} — {action}")

        self._send_json({"ok": True, "action": action, "task_id": task_id})
    except ValueError as e:
        self._send_error_json(str(e))
```

Also fix `_handle_task_update` to pass `owner`:

```python
# In _handle_task_update, replace the update_task call:
task = taskboard.update_task(
    int(task_id),
    status=status,
    owner=body.get("owner"),
)
```

- [ ] **Step 2: Test endpoints manually**

```bash
# List plans
curl -s http://localhost:7777/api/plan/list | python3 -m json.tool

# Load a plan
curl -s -X POST http://localhost:7777/api/plan/load \
  -H "Content-Type: application/json" \
  -d '{"path": "/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/docs/superpowers/plans/2026-03-20-tts-persistent-process-fix.md"}' | python3 -m json.tool
```

- [ ] **Step 3: Commit**

```bash
git add lib/dashboard_server.py
git commit -m "feat: add plan load, deploy, progress, and review API endpoints"
```

---

### Task 12: Plan Execution UI

**Files:**
- Modify: `dashboard.html`

This is the largest UI task. Adds LOAD PLAN button, plan picker modal, active plan banner, enhanced task cards with progress bars, assign dropdowns, review modal, and SSE subtask handling.

- [ ] **Step 1: Add LOAD PLAN button to mission intake bar**

Find the DEPLOY button in the intake bar (line ~1676). Add after it:

```html
<button class="deploy-btn" onclick="openPlanPicker()" style="background:var(--s3x-red-deep);border-color:var(--s3x-red);color:#fff">LOAD PLAN</button>
```

- [ ] **Step 2: Add plan picker modal HTML**

Add before the closing `</body>`:

```html
<div class="plan-picker-overlay" id="plan-picker-overlay" style="display:none" onclick="if(event.target===this)closePlanPicker()">
  <div class="plan-picker-modal">
    <div class="panel-header"><span class="panel-label">SELECT PLAN</span></div>
    <div style="padding:10px">
      <input class="s3x-input" id="plan-search" placeholder="Search plans..." oninput="filterPlans()" style="width:100%;margin-bottom:8px">
      <div id="plan-list" style="max-height:300px;overflow-y:auto"></div>
      <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:12px;padding-top:8px;border-top:1px solid var(--s3x-border-hard)">
        <button class="session-btn" onclick="closePlanPicker()">CANCEL</button>
        <button class="session-btn" onclick="loadSelectedPlan()" style="background:var(--s3x-red-deep);color:#fff;border-color:var(--s3x-red);font-weight:bold">LOAD &amp; DEPLOY</button>
      </div>
    </div>
  </div>
</div>
```

Add CSS:

```css
.plan-picker-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.7); z-index: 100; display: flex; align-items: center; justify-content: center; }
.plan-picker-modal { background: var(--s3x-base-primary); border: 1px solid var(--s3x-border-hard); width: 500px; max-width: 90vw; box-shadow: 0 4px 24px rgba(0,0,0,0.5); }
.plan-entry { border: 1px solid var(--s3x-border-hard); padding: 8px 10px; margin-bottom: 4px; cursor: pointer; background: var(--s3x-base-deep); }
.plan-entry:hover { border-color: var(--s3x-red); }
.plan-entry.selected { border-left: 3px solid var(--s3x-red); }
.s3x-input { background: var(--s3x-base-surface); border: 1px solid var(--s3x-border-hard); color: var(--s3x-chrome-mid); padding: 6px 8px; font-family: inherit; font-size: 11px; }
```

- [ ] **Step 3: Add active plan banner**

Add after the mission intake bar div:

```html
<div class="plan-banner" id="plan-banner" style="display:none">
  <span style="color:var(--s3x-red);font-family:'Silkscreen',monospace;font-size:8px;letter-spacing:2px">ACTIVE PLAN</span>
  <span id="plan-banner-name" style="color:var(--s3x-text-primary);font-size:10px;flex:1"></span>
  <span id="plan-banner-progress" style="color:var(--s3x-signal-go);font-size:9px"></span>
  <button class="session-btn" onclick="deployPlanTasks()" style="background:var(--s3x-red-deep);color:#fff;border-color:var(--s3x-red);font-size:9px;padding:3px 10px">DEPLOY ALL</button>
</div>
```

CSS:

```css
.plan-banner { padding: 6px 10px; background: linear-gradient(90deg, var(--s3x-red-glow), transparent); border-bottom: 1px solid var(--s3x-border-hard); display: flex; align-items: center; gap: 8px; }
```

- [ ] **Step 4: Enhance renderTasks() with progress bars and controls**

Modify the `renderTasks()` function (line ~2138). In the task card HTML template, add after the title/priority section:

```javascript
// Inside renderTasks, for each task tile:
const subtasks = t.subtasks || [];
const progress = t.progress || 0;
const totalSteps = subtasks.length;
const doneSteps = subtasks.filter(s => s.checked).length;
const currentStep = subtasks.find(s => !s.checked);

let progressHtml = '';
if (totalSteps > 0) {
  const barColor = t.status === 'completed' ? 'var(--s3x-signal-go)' :
                   t.status === 'in_progress' ? 'var(--s3x-blue)' : 'var(--s3x-signal-caution)';
  progressHtml = `
    <div style="margin-top:6px;height:3px;background:var(--s3x-base-raised);overflow:hidden">
      <div style="width:${progress * 100}%;height:100%;background:${barColor};transition:width 0.3s"></div>
    </div>
    <div style="color:var(--s3x-text-muted);font-size:8px;margin-top:2px">
      ${doneSteps}/${totalSteps} steps${currentStep ? ' — ' + currentStep.description : ''}
    </div>
  `;
}

// Assign dropdown for pending tasks
let assignHtml = '';
if (t.status === 'pending' && !t.owner) {
  assignHtml = `<select class="task-assign-select" onchange="assignTask(${t.task_id}, this.value)" style="font-size:9px;background:var(--s3x-base-deep);color:var(--s3x-chrome-dim);border:1px solid var(--s3x-border-hard);padding:2px;margin-top:4px">
    <option value="">Assign...</option>
    ${agents.filter(a => a.status === 'online' && a.role !== 'team-lead').map(a => `<option value="${a.name}">${a.name}</option>`).join('')}
  </select>`;
}

// Review button for completed tasks
let reviewHtml = '';
if (t.status === 'completed') {
  reviewHtml = `<button onclick="event.stopPropagation();openReview(${t.task_id})" style="font-size:8px;background:none;border:1px solid var(--s3x-signal-go);color:var(--s3x-signal-go);padding:2px 6px;cursor:pointer;margin-top:4px">REVIEW</button>`;
}
```

Append `progressHtml + assignHtml + reviewHtml` to each task card's innerHTML.

- [ ] **Step 5: Add plan picker + deploy + review JS functions**

```javascript
let _selectedPlanPath = '';
let _activePlanTaskIds = JSON.parse(localStorage.getItem('activePlanTaskIds') || '[]');
let _allPlans = [];

// Restore plan banner on page load
if (_activePlanTaskIds.length > 0) {
  const bannerName = localStorage.getItem('activePlanName') || 'plan';
  document.getElementById('plan-banner').style.display = 'flex';
  document.getElementById('plan-banner-name').textContent = bannerName;
  updatePlanBannerProgress();
}

async function openPlanPicker() {
  const result = await api('/api/plan/list');
  if (!result.ok) { toast('Failed to load plans', 'error'); return; }
  _allPlans = result.plans || [];
  renderPlanList(_allPlans);
  document.getElementById('plan-picker-overlay').style.display = 'flex';
}

function closePlanPicker() {
  document.getElementById('plan-picker-overlay').style.display = 'none';
}

function renderPlanList(plans) {
  document.getElementById('plan-list').innerHTML = plans.map(p => `
    <div class="plan-entry ${p.path === _selectedPlanPath ? 'selected' : ''}" onclick="selectPlan('${p.path}')">
      <div style="display:flex;justify-content:space-between">
        <span style="color:var(--s3x-text-primary);font-size:11px;font-weight:bold">${esc(p.filename)}</span>
        <span style="color:var(--s3x-red);font-size:9px">${p.task_count} tasks</span>
      </div>
      <div style="color:var(--s3x-chrome-dim);font-size:10px;margin-top:2px">${esc(p.goal || p.title)}</div>
    </div>
  `).join('');
}

function filterPlans() {
  const q = document.getElementById('plan-search').value.toLowerCase();
  renderPlanList(_allPlans.filter(p => p.filename.toLowerCase().includes(q) || (p.title || '').toLowerCase().includes(q)));
}

function selectPlan(path) {
  _selectedPlanPath = path;
  renderPlanList(_allPlans);
}

async function loadSelectedPlan() {
  if (!_selectedPlanPath) { toast('Select a plan first', 'warn'); return; }
  closePlanPicker();

  const result = await api('/api/plan/load', { method: 'POST', body: { path: _selectedPlanPath } });
  if (!result.ok) { toast(result.error || 'Failed', 'error'); return; }

  _activePlanTaskIds = result.task_ids;
  localStorage.setItem('activePlanTaskIds', JSON.stringify(_activePlanTaskIds));
  localStorage.setItem('activePlanName', _selectedPlanPath.split('/').pop());
  toast('Plan loaded: ' + result.plan.title + ' (' + result.plan.task_count + ' tasks)');

  // Show banner
  document.getElementById('plan-banner').style.display = 'flex';
  document.getElementById('plan-banner-name').textContent = _selectedPlanPath.split('/').pop();

  loadTasks();
  updatePlanBannerProgress();
}

async function deployPlanTasks() {
  if (!_activePlanTaskIds.length) { toast('No plan loaded', 'warn'); return; }
  if (!confirm('Deploy agents for all plan tasks?')) return;

  const result = await api('/api/plan/deploy', { method: 'POST', body: { task_ids: _activePlanTaskIds } });
  if (!result.ok) { toast(result.error || 'Deploy failed', 'error'); return; }

  const launched = (result.deployed || []).filter(d => d.status === 'launched').length;
  toast(launched + ' agents deployed for plan tasks');
  loadTasks();
  loadRoster();
  updatePlanBannerProgress();
}

async function assignTask(taskId, agent) {
  if (!agent) return;
  await api('/api/task/update', { method: 'POST', body: { task_id: taskId, status: 'in_progress', owner: agent } });
  toast('Task assigned to ' + agent);
  loadTasks();
}

async function openReview(taskId) {
  // Find task data
  const tasksResult = await api('/api/tasks');
  const task = (tasksResult || []).find(t => t.task_id === taskId);
  if (!task) { toast('Task not found', 'error'); return; }

  const steps = (task.subtasks || []).map(s =>
    `<div style="font-size:10px;color:var(--s3x-signal-go);padding:2px 0">${s.checked ? '✓' : '○'} ${esc(s.description)}</div>`
  ).join('');

  const modal = document.createElement('div');
  modal.className = 'plan-picker-overlay';
  modal.onclick = e => { if (e.target === modal) modal.remove(); };
  modal.innerHTML = `
    <div class="plan-picker-modal">
      <div class="panel-header"><span class="panel-label">REVIEW</span><span style="flex:1"></span><span style="font-size:9px;color:var(--s3x-chrome-dim)">Task ${taskId}: ${esc(task.title)} · ${task.owner || 'unassigned'}</span></div>
      <div style="padding:12px">
        <div style="margin-bottom:10px">
          <div style="font-family:'Silkscreen',monospace;color:var(--s3x-chrome-dim);font-size:8px;letter-spacing:2px;margin-bottom:4px">STEPS</div>
          ${steps}
        </div>
        <textarea id="review-feedback" placeholder="Feedback (optional)..." class="s3x-input" style="width:100%;height:50px;resize:vertical;margin-bottom:10px"></textarea>
        <div style="display:flex;gap:6px;justify-content:flex-end">
          <button onclick="submitReview(${taskId},'reject',this.closest('.plan-picker-overlay'))" style="background:none;border:1px solid var(--s3x-signal-halt);color:var(--s3x-signal-halt);font-size:9px;padding:4px 10px;cursor:pointer">REJECT</button>
          <button onclick="submitReview(${taskId},'request_changes',this.closest('.plan-picker-overlay'))" style="background:none;border:1px solid var(--s3x-signal-caution);color:var(--s3x-signal-caution);font-size:9px;padding:4px 10px;cursor:pointer">CHANGES</button>
          <button onclick="submitReview(${taskId},'approve',this.closest('.plan-picker-overlay'))" style="background:rgba(51,187,85,0.1);border:1px solid var(--s3x-signal-go);color:var(--s3x-signal-go);font-size:9px;padding:4px 10px;cursor:pointer;font-weight:bold">APPROVE ✓</button>
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(modal);
}

async function submitReview(taskId, action, overlay) {
  const feedback = document.getElementById('review-feedback')?.value || '';
  await api('/api/task/review', { method: 'POST', body: { task_id: taskId, action, feedback } });
  toast('Task ' + action + 'd');
  overlay.remove();
  loadTasks();
}
```

- [ ] **Step 6: Add SSE handler for subtask events**

In `connectSSE()` (line ~3196), add after the existing `task` event handler:

```javascript
es.addEventListener('subtask', e => {
  try {
    const data = JSON.parse(e.data);
    // Reload tasks to update progress bars
    loadTasks();
    // Update plan banner progress
    updatePlanBannerProgress();
  } catch(err) {}
});
```

Add:

```javascript
function updatePlanBannerProgress() {
  if (!_activePlanTaskIds.length) return;
  api('/api/tasks').then(tasks => {
    const planTasks = (tasks || []).filter(t => _activePlanTaskIds.includes(t.task_id));
    const done = planTasks.filter(t => t.status === 'completed').length;
    document.getElementById('plan-banner-progress').textContent = done + '/' + planTasks.length;
  });
}
```

- [ ] **Step 7: Test end-to-end**

1. Click LOAD PLAN → plan picker opens, shows available plans
2. Select the TTS fix plan → click LOAD & DEPLOY
3. Tasks appear in QUEUED column with progress bars
4. Click DEPLOY ALL → agents launch, tasks move to ACTIVE
5. Assign a pending task via dropdown
6. When a task completes, click REVIEW → approve/reject

- [ ] **Step 8: Commit**

```bash
git add dashboard.html
git commit -m "feat: add plan execution UI — picker, progress bars, deploy, review"
```

---

## Verification Checklist

After all tasks complete:

- [ ] Short text tasks (existing functionality) still work — no regression
- [ ] Health bar shows correct green/red dots for VOICE/DASH/ESCO
- [ ] DEPLOY TEAM launches multiple agents
- [ ] AUTO badges toggle listener daemons correctly
- [ ] Agent register/deregister works from dashboard
- [ ] File browser browses directories and reads files
- [ ] Git tab shows status and commits
- [ ] Diff tab renders red/green diff correctly
- [ ] LOAD PLAN opens picker with available plans
- [ ] Plan tasks appear with progress bars in Kanban
- [ ] DEPLOY ALL launches agents and assigns tasks
- [ ] Assign dropdown on pending tasks works
- [ ] REVIEW modal shows steps and allows approve/reject
- [ ] Plan banner shows correct progress count
- [ ] All existing tests pass: `python3 -m pytest tests/ -v`
- [ ] No Python pip dependencies added
- [ ] All file writes use atomic pattern
