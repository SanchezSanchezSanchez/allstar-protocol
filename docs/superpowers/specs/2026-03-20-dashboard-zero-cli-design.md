# CARNALLSTARS3X Dashboard — Zero-CLI Operations

## Goal
Make the CARNALLSTARS3X dashboard the single command center for all team orchestration. Zero CLI commands needed for any operational task — plan execution, agent management, file browsing, and code review all happen from the browser at localhost:7777.

## Architecture
Three feature blocks integrated into the existing 3664-line single-file dashboard (dashboard.html) with Python stdlib backend (dashboard_server.py). No new apps, no new pages — everything extends the current Kanban-based Mission Board, Transmissions panel, Intel Stream, and Weapon Rack. Backend uses existing lib/ modules (taskboard.py, roster.py, cli_launcher.py, message_bus.py, voice_router.py) extended with new endpoints.

## Tech Stack
- Frontend: Vanilla HTML/CSS/JS (single-file dashboard.html, S3XUI design system)
- Backend: Python stdlib HTTP server (dashboard_server.py, no pip dependencies)
- Communication: Filesystem-based (inbox/outbox JSON files, taskboard.json, roster.json)
- Voice: VOXXXTEND speak scripts via /api/speak

---

## Feature Block 1: Plan Execution Flow

### What It Does
Load a plan document, parse it into tasks with subtasks/steps, bulk-deploy agents, and track progress live — all from the Mission Board panel.

### UI Changes (dashboard.html)

**Mission intake bar** — Add LOAD PLAN button (red, btn-red style) next to existing DEPLOY button:
```
[New mission objective...] [Med v] [Unassigned v] [#1 Fix TTS...] [DEPLOY] [LOAD PLAN]
```

**Active plan banner** — Appears below intake bar when a plan is loaded. Shows plan filename, task progress (e.g. "3/5"), and DEPLOY ALL button. Uses red-glow gradient background matching the sarape accent.

**Task cards in Kanban columns** — Extended with:
- Progress bar (3px height, colored by status: green=complete, blue=active, yellow=pending)
- Step count text below progress bar (e.g. "3/5 steps — Write minimal implementation")
- Assign dropdown on `pending` (QUEUED) cards (select from online agents, triggers assignment + launch)
- REVIEW button on `completed` (CLEARED) cards (opens review modal)

**Status terminology mapping** — The dashboard displays friendly column names but the taskboard uses these status values internally:
- QUEUED column = `status: "pending"`
- ACTIVE column = `status: "in_progress"`
- CLEARED column = `status: "completed"`
- OBSTRUCTED column = `status: "blocked"`

**Plan picker modal** — Triggered by LOAD PLAN button. Dark overlay modal matching existing modal style (see agent modal at line 3003). Contains:
- Search input (s3x-input style)
- Scrollable list of plan files from configurable directories
- Each plan entry shows: filename, task count, one-line description (parsed from plan header)
- Selected plan highlighted with red left border
- Bottom bar: CANCEL + LOAD & DEPLOY buttons

**Review modal** — Triggered by REVIEW button on cleared tasks. Shows:
- Completed steps (green checkmarks)
- Changed files (clickable, opens Files panel to that file)
- Feedback textarea
- REJECT / REQUEST CHANGES / APPROVE buttons

### Backend Changes

**New file: lib/plan_parser.py**
Parses markdown plan documents into structured task data. Extracts:
- Plan title and goal from header
- `### Task N: Name` blocks as individual tasks
- `- [ ] **Step N:** description` lines as subtask steps
- `**Files:**` sections for file references
- Returns list of dicts: `{title, steps: [{description, checked}], files: [paths], task_number}`

**New endpoints in dashboard_server.py:**
- `GET /api/plan/list?dir=` — List .md files in plan directories (default: project's `docs/superpowers/plans/`). Returns `[{filename, path, title, goal, task_count}]` parsed from each file's header.
- `POST /api/plan/load` — Body: `{path}`. Parses plan, creates taskboard entries (one per `### Task N`), returns `{ok: true, task_ids: [int], plan: {title, goal, task_count}}`. Each task gets `subtasks` field (list of step dicts) and `plan_ref` field (path to source plan). If parser extracts zero tasks, returns `{ok: false, error: "No tasks found — plan must use '### Task N: Name' headers"}`.
- `POST /api/plan/deploy` — Body: `{task_ids, agent_assignments?}`. For each task: assigns to specified agent (or round-robin from online agents), launches agent with task brief via cli_launcher, sends inbox message with task details. Returns `{ok: true, deployed: [{task_id, agent, status}], failed: [{task_id, reason}]}`.
- `POST /api/task/progress` — Body: `{task_id, step_index, checked}`. Updates a subtask step's completion status. Returns updated task.
- `POST /api/task/review` — Body: `{task_id, action: "approve"|"reject"|"request_changes", feedback?}`. Updates task status, sends feedback to agent inbox.

**Extended: lib/taskboard.py**
- Add `subtasks` field to task schema: `[{description, checked, step_number}]`
- Add `plan_ref` field: path to source plan document
- Add `progress` computed field: `checked_count / total_steps`
- `update_task()` accepts `owner` field (currently only passes `status`)

**Extended: POST /api/task/update in dashboard_server.py**
- Forward `owner` field to `taskboard.update_task()` (currently omitted)

### SSE Integration
Progress updates push via existing SSE connection (`/api/sse`). The flow:
1. Agent completes a step → sends inbox message with type `step_complete` and body `{task_id, step_index}`
2. Dashboard server detects this in the inbox watcher / activity log
3. Server pushes SSE event type `subtask` with payload `{task_id, step_index, checked: true, progress: 0.6}`
4. Frontend `connectSSE()` (line 3196) handles `subtask` events — updates the matching task card's progress bar and step text

The existing `connectSSE()` function already handles `task` event types. Add `subtask` as a new event type alongside it.

---

## Feature Block 2: File Browser + Diff Viewer

### What It Does
Browse project files, view file contents, see git status/diffs — all from a slide-out panel on the right side of the dashboard. Triggered by a FILES button in the top bar or automatically when reviewing agent output.

### UI Changes (dashboard.html)

**Top bar** — Add FILES button next to SAVE/LOAD in the session buttons area (line 1637-1640). Same `session-btn` class styling.

**Files panel** — Slide-out panel from the right edge, same width as Intel Stream (~300px). Three tabs: FILES / GIT / DIFF. Panel border-left uses purple accent (s3x-purple). Toggle replaces/overlays Intel Stream.

**FILES tab:**
- Breadcrumb path bar at top (clickable segments)
- Directory tree with folder icons and file entries
- Modified files show yellow `M` indicator + `+N -N` change counts
- Added files show green `A` indicator
- Click folder to navigate, click file to open content viewer below tree
- Content viewer: monospace text display, basic syntax coloring (comments grey, strings green, keywords purple)

**GIT tab:**
- Branch name with purple accent
- Changed files count
- Recent commits list (hash in gold, message in primary text, time in muted)
- Click any changed file to switch to DIFF tab

**DIFF tab:**
- File path header with change stats
- Unified diff rendering: deleted lines in red background (rgba), added lines in green background (rgba)
- Hunk headers in muted text with border separator
- Scroll within panel

### Backend Changes

**New endpoints in dashboard_server.py:**
- `GET /api/files/list?path=&depth=` — List directory contents. Returns `[{name, type: "file"|"dir", size, modified}]`. Respects ignore patterns (.git, node_modules, __pycache__, .DS_Store). Default depth=1, max depth=3. Path must be within allowed roots (configurable).
- `GET /api/files/read?path=` — Read file contents. Size cap at 100KB. Rejects binary files (check first 512 bytes for null bytes; if found, return `{error: "Binary file"}` instead). Returns `{content, size, lines}`. Path validated against allowed roots.
- `GET /api/git/diff?file=` — Git diff for a specific file. Runs `git diff -- <file>` in the project root (NOT a user-specified cwd — prevents path traversal). Returns `{diff_text, additions, deletions}`. The working directory is always `PROTOCOL_ROOT` or the loaded plan's project root (stored server-side, never from query params).
- Existing: `GET /api/git/status` and `GET /api/git/log` — already implemented, just need frontend wiring.

**Security: Allowed roots configuration**
File browser paths restricted to a server-side allowlist. Implementation:
- Default root: `PROTOCOL_ROOT` (always allowed)
- When a plan is loaded, its target project directory is added to allowed roots (stored in server-level `_allowed_roots` set)
- Validation function: `Path(requested).resolve()` must satisfy `resolved.is_relative_to(allowed_root)` for at least one allowed root. Symlinks are resolved before checking.
- `/api/files/list` has a subprocess timeout of 10 seconds and max depth of 3 to prevent expensive recursive listings on large directories.
- `/api/git/diff` does NOT accept a `cwd` parameter — it uses the server-side allowed root that contains the requested file. This prevents arbitrary directory traversal.

---

## Feature Block 3: Agent Management

### What It Does
Bulk launch/shutdown agents, toggle auto-responders, add/remove agents from roster, system health monitoring, and task review/approval — all from the Weapon Rack and agent modals.

### UI Changes (dashboard.html)

**Weapon Rack enhancements:**
- **DEPLOY TEAM button** — Red button at right end of weapon rack. Launches all offline agents that have a configured launcher script. Uses existing `cli_launcher.launch()` for each.
- **Health bar** — Small indicator strip at left end of weapon rack. Three dots: VOICE (checks :5050 health), DASH (always green if visible), ESCO (existing status). Green dot = ok, red dot = down.
- **Auto-responder badge** — Small `AUTO` badge on each weapon slot. Green border + `AUTO ●` when listener daemon is running for that agent. Grey border + `AUTO ○` when inactive. Click toggles the listener.

**Agent modal enhancements:**
- **Add Agent** — New button below weapon rack (or in a roster management section). Opens form: agent name, CLI type dropdown, model, context window, voice. Calls roster.register().
- **Remove Agent** — In agent modal's Configure tab. Red "DEREGISTER" button. Confirms before removing. Calls roster.deregister().

**Task card enhancements** (implemented in Block 1, listed here for dependency awareness):
- **Assign dropdown** — On `pending` (QUEUED) task cards. Select from online agents. On selection, calls `/api/task/update` with owner + calls `/api/launch` to start the agent with the task brief.
- **REVIEW button** — On `completed` (CLEARED) task cards. Opens review modal (described in Feature Block 1).
- These enhancements depend on Block 1's subtask schema and review modal — implement them as part of Block 1, not Block 3.

### Backend Changes

**New endpoints in dashboard_server.py:**
- `POST /api/deploy` — Bulk launch. Iterates offline agents with configured launchers. Launches each, updates roster status. Returns `{launched: [names], failed: [names]}`.
- `POST /api/listener/start` — Body: `{agent}`. Starts `bin/agent_listener.py <agent> --daemon`. Tracks PID.
- `POST /api/listener/stop` — Body: `{agent}`. Kills listener process by PID.
- `GET /api/listener/status` — Returns `{agent: running|stopped}` for all agents.
- `POST /api/agents/register` — Body: `{name, cli_type, model, context_window, voice, role}`. Calls `roster.register()`.
- `POST /api/agents/deregister` — Body: `{name}`. Calls `roster.deregister()`. Confirms agent is offline first. Uses POST (not DELETE) because the server only implements do_GET/do_POST/do_OPTIONS handlers.
- `GET /api/health` — Checks voice server (:5050/health), dashboard (self), ESCO status. Returns `{voice: ok|down, dashboard: ok, esco: active|inactive}`.

**Extended: lib/roster.py**
- Existing `register()` and `deregister()` functions — already implemented, just need API routes.
- **Fix required:** `save_roster()` currently uses raw `open(ROSTER_FILE, "w")` with no atomic write or fcntl locking. Must be updated to use tempfile + os.replace pattern (matching taskboard.py) and fcntl.flock for concurrent access safety, since register/deregister will now be called from API requests.

---

## Design Constraints

1. **Single HTML file** — All frontend goes in dashboard.html. No build tools, no frameworks, no bundlers.
2. **Python stdlib only** — No pip dependencies for backend. Uses http.server, json, os, subprocess, pathlib, fcntl.
3. **S3XUI design system** — All new UI uses existing CSS variables (--s3x-red, --s3x-signal-go, etc.), Silkscreen font for labels, monospace for content, dark void backgrounds, red accents.
4. **Atomic writes** — All file mutations use tempfile + os.rename pattern (existing convention).
5. **fcntl locking** — Taskboard writes use file locking (existing pattern in taskboard.py).
6. **No breaking changes** — All existing functionality must continue working. New features are additive.

## File Inventory

| File | Action | What |
|------|--------|------|
| `dashboard.html` | Modify | Add LOAD PLAN button, plan banner, progress bars, FILES panel, health bar, DEPLOY TEAM, auto-responder badges, review modal |
| `lib/dashboard_server.py` | Modify | Add /api/plan/*, /api/files/*, /api/health, /api/deploy, /api/listener/*, /api/agents/register, /api/task/progress, /api/task/review endpoints |
| `lib/plan_parser.py` | Create | Markdown plan parser — extracts tasks and steps |
| `lib/taskboard.py` | Modify | Add subtasks, plan_ref, progress fields to task schema; accept owner in update_task |
| `lib/roster.py` | Modify | Add atomic writes (tempfile + os.replace) and fcntl locking to save_roster() |
| `lib/cli_launcher.py` | None | Already has launch/kill — just needs bulk deploy route |

## Testing Strategy

- Plan parser: unit tests with sample plan markdown
- API endpoints: integration tests using urllib (stdlib)
- Frontend: manual testing via dashboard in browser
- SSE: verify progress updates push in real-time
- Edge cases: empty plans, plans with no tasks, malformed markdown, agents failing to launch

## Dependencies Between Blocks

```
Block 1 (Plan Flow) ──uses──> Block 2 (File Browser) for viewing plan docs
Block 1 (Plan Flow) ──uses──> Block 3 (Agent Mgmt) for DEPLOY ALL + assign
Block 3 (Agent Mgmt) ──uses──> Block 2 (File Browser) for review flow diffs
```

Build order: Block 3 first (agent management primitives — health bar, deploy team, auto-responder, roster add/remove; but NOT task card enhancements which depend on Block 1), then Block 2 (file browser + diff viewer), then Block 1 (plan flow — ties everything together including task cards with progress bars, assign dropdowns, review modal).

## Expected Plan Format

Plans must follow the superpowers writing-plans format. The parser expects:
- `# Title` as the plan title
- `**Goal:**` line for the one-line description
- `### Task N: Name` as task headers (exact format: `###` + `Task` + number + `:` + name)
- `- [ ] **Step N:** description` as subtask steps (checkbox syntax)
- `**Files:**` section for file references

If the parser finds zero `### Task` headers, it returns an error rather than silently creating no tasks.
