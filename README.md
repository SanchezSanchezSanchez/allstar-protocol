# ALLSTAR PROTOCOL

Universal multi-CLI AI team coordination system. Claude Code, Gemini, Qwen, Codex, Vibe (Mistral), OpenCode, Ollama, and ESCO work as one coordinated team through a shared filesystem-based communication layer.

No message broker. No external dependencies. No pip packages. Pure Python stdlib on top of a filesystem that every agent can read and write.

---

## What It Is

ALLSTAR PROTOCOL is a coordination layer, not an AI itself. It gives a team of heterogeneous AI CLIs a shared task board, per-agent message inboxes, a result outbox, a live dashboard, and a voice system — all built on atomic file operations and POSIX file locking.

Claude Code (`claude-lead`) acts as the team lead and orchestrator. Every other agent is autonomous: they read their inbox, do the work, write results to outbox, and update the task board.

The dashboard at `localhost:7777` is the command center. It shows everything in real time.

---

## Architecture

```
CARNALLSTAR3X/
  taskboard.json          Shared task state (version 1.0, fcntl-locked)
  taskboard.json.lock     Lock companion for taskboard
  roster.json             Full team roster: agents, models, context windows, voices
  voices.json             Agent -> VOXXXTEND speak script mapping
  activity_log.jsonl      Append-only event stream (all agents write here)
  prompts.json            Saved prompt bank (editable via dashboard)
  dashboard.html          Single-file PWA command center
  manifest.json           PWA manifest (installable on macOS/iOS)
  inbox/
    {agent_name}/         Per-agent message directory
      {timestamp}_{from}.json   Incoming message
      {timestamp}_{from}.read   Read marker (touch on consume)
  outbox/
    {task_id}_{agent}.md  Completed work results (markdown)
    {task_id}_{agent}.json  Completed work results (JSON)
  sent/                   Message archive (copies of sent messages)
  sessions/               Dashboard session save/load files
  uploads/                File uploads via dashboard
  lib/
    orchestrator.py       Master coordinator (deploy/assign/collect/broadcast/shutdown)
    taskboard.py          Task board engine (fcntl locking, state machine)
    message_bus.py        File-based IPC (send/read/watch/drop/collect/clear)
    roster.py             Agent registry (register/update/deregister/context)
    voice_router.py       Voice dispatch to VOXXXTEND speak scripts
    cli_launcher.py       CLI process launcher with PID tracking
    dashboard_server.py   REST API + static server (port 7777, stdlib only)
    activity_log.py       Unified JSONL event logger (fcntl-locked appends)
    esco_bridge.py        VOXXXTEND STT -> claude-lead inbox bridge
    voice_notifier.py     System-level voice notifications
    message_archive.py    Sent message archival
  bin/
    dashboard.sh          One-command dashboard launcher (starts server + opens browser)
    speak_agent.sh        Universal voice wrapper (routes to voice_router.py)
    launch_agents.sh      Launch all agent listeners with voice queuing
    killall_agents.sh     Full kill: listeners, audio, PID files, roster update
    agent_listener.py     Per-agent inbox poller -> CLI executor -> dashboard poster
    esco_listener.py      ESCO companion listener
    allstar_sync.sh       Session sync utility
    check_lead_inbox.py   Quick lead inbox check
    monitor.sh            Process monitor
  launchers/
    launch_gemini.sh      Gemini launch with protocol injection + retry/backoff
    launch_codex.sh       Codex launch
    launch_qwen.sh        Qwen launch
    launch_claude-code.sh Claude Code launch
  templates/
    protocol_injection.md Agent bootstrap prompt template
    message_template.json Canonical message structure
  .pids/                  PID files for tracked background agents ({agent}.pid, {agent}.log)
```

---

## Agent Roster

11 agents. Each has a unique CLI type, model, context window, role, and voice.

| Agent | CLI Type | Model | Context | Role | Voice |
|---|---|---|---|---|---|
| claude-lead | claude-code | claude-opus-4-6 (1M) | 1,000,000 | team-lead | Star |
| teammate-1 | claude-code | claude-opus-4-6 (1M) | 1,000,000 | teammate | Victoria |
| teammate-2 | claude-code | claude-opus-4-6 (1M) | 1,000,000 | teammate | Bellucci |
| teammate-3 | claude-code | claude-opus-4-6 (1M) | 1,000,000 | teammate | Ara |
| teammate-4 | claude-code | claude-opus-4-6 (1M) | 1,000,000 | teammate | Gloria |
| gemini | gemini-cli | gemini-3.1-pro-preview | 1,000,000 | independent | Hawley |
| qwen | qwen-cli | qwen-coder | 1,000,000 | independent | Jadakiss |
| codex | codex-cli | GTP-5.4 | 2,000,000 | independent | Sexoseed |
| vibe | vibe | mistral-devstral-2 | 128,000 | independent | Busta |
| opencode | opencode | opencode | 200,000 | independent | Juiceman |
| ollama | ollama | ollama-local | 128,000 | independent | Beatking |
| esco | esco | qwen-3.5-4B (local) | 32,000 | independent | Snoop |

ESCO is the local companion agent — Qwen3.5-4B brain, Snoop voice. It runs on-device and bridges voice input to claude-lead's inbox via the ESCO bridge.

---

## Dashboard

Start it:

```bash
bin/dashboard.sh                    # starts server, opens browser
bin/dashboard.sh --no-browser       # server only
bin/dashboard.sh --port 8888        # custom port
ALLSTAR_DASHBOARD_PORT=8080 bin/dashboard.sh   # env var
```

The server runs at `localhost:7777` by default. Auto-opens the browser.

### Security

Loopback (127.0.0.1, ::1) is always allowed. Remote clients require:
```
Authorization: Bearer <token>
```
Token is generated on first run and stored in `.auth_token` (mode 600).

### Dashboard Panels

The dashboard is a single-file PWA (installable on macOS/iOS via manifest.json). S3XUI V1 design — black void, red primary, Silkscreen LED font. Panels:

**Mission Board (Kanban)** — Four-column task board: PENDING, IN PROGRESS, BLOCKED, DONE. Drag-and-drop capable. Shows task ID, title, priority, owner, dependencies.

**Transmissions (Chat)** — Live inter-agent message feed. Send messages from any agent to any agent via the dashboard UI. Message types: task, result, status, shutdown, chat, direct.

**Intel Stream** — Real-time activity log. Every action across all agents streams here. Color-coded by level: info, warn, error.

**Agent Cards** — One card per agent. Shows status (online/offline/busy), voice assignment, model, context window, last seen timestamp. LED status indicators.

**LED Marquee** — Scrolling status strip across the top. Team name, active agent count, total context window tokens.

**Prompt Bank** — Saved prompts you can fire at any agent. Editable in the dashboard, persisted to `prompts.json`.

**Session Save/Load** — Save the full dashboard state (tasks, messages, roster view) to `sessions/` and reload it. Named sessions.

**Pop-out Chat** — Detachable chat window for monitoring transmissions in a separate window while working.

**Fullscreen Mode** — F key or button. Full-screen command center layout.

**Open File** — POST to `/api/open` opens a file in Finder or a URL in the browser from the dashboard. No terminal required.

---

## REST API

Server: `http://localhost:7777`

```
GET  /                         dashboard.html
GET  /api/status               roster + tasks + processes + activity count
GET  /api/roster               roster.json + computed total_context
GET  /api/tasks                taskboard.json task list
GET  /api/messages/{agent}     inbox messages for agent
GET  /api/logs/{agent}         last 50 lines of .pids/{agent}.log
GET  /api/activity             last 100 activity_log.jsonl entries
GET  /api/prompts              prompts.json contents
POST /api/prompts              save to prompts.json
POST /api/send                 {from, to, type, subject, body}
POST /api/speak                {agent, message}
POST /api/launch               {cli, agent, task}
POST /api/shutdown/{agent}     send shutdown + kill process
GET  /api/open                 open path/URL
POST /api/open                 {path}
```

---

## CLI Commands

All paths relative to `CARNALLSTAR3X/`. Run from the project root or supply full paths.

### Orchestrator — Master Control

```bash
python lib/orchestrator.py status
# Full team status: roster, running processes, task board, unread messages, total context

python lib/orchestrator.py deploy
# Launch all available CLIs as idle agents

python lib/orchestrator.py deploy --cli gemini,qwen
# Launch specific CLIs only

python lib/orchestrator.py assign gemini "Audit auth module"
# Create task on board and send to agent inbox

python lib/orchestrator.py assign gemini "Audit auth module" "Review /src/auth/ for security issues" high
# With description and priority (critical|high|medium|low)

python lib/orchestrator.py collect
# Gather all results from outbox/

python lib/orchestrator.py collect --task-id 42
# Collect results for specific task

python lib/orchestrator.py broadcast "Context window check required"
# Send message to all online agents (excludes claude-lead)

python lib/orchestrator.py shutdown gemini
# Shutdown one agent (sends shutdown message + kills process)

python lib/orchestrator.py shutdown
# Shutdown all agents except claude-lead

python lib/orchestrator.py roster
# Print full roster table

python lib/orchestrator.py context
# Show total context window (online only + all agents)

python lib/orchestrator.py detect
# Show which CLIs are installed and in PATH
```

### Task Board

```bash
python lib/taskboard.py list
# All tasks grouped by status (in_progress, pending, blocked, completed)

python lib/taskboard.py list --status pending
# Filter by status: pending|in_progress|completed|blocked

python lib/taskboard.py list --owner gemini
# Filter by owner

python lib/taskboard.py list -v
# Verbose: show description, dependencies, output_ref, timestamps

python lib/taskboard.py create --title "Refactor auth module"
# Create task (default priority: medium)

python lib/taskboard.py create --title "Fix critical bug" --priority critical --owner gemini --description "Null pointer in session handler" --dependencies 3,5
# Full options. --dependencies accepts comma-separated task IDs

python lib/taskboard.py update --id 7 --status in_progress
# Update task status (enforces state machine)

python lib/taskboard.py update --id 7 --status completed --output-ref outbox/7_gemini.md
# Mark done with output reference

python lib/taskboard.py update --id 7 --owner codex
# Reassign owner

python lib/taskboard.py claim --agent gemini
# Auto-claim: takes highest-priority unclaimed pending task

python lib/taskboard.py claim --agent gemini --id 7
# Claim specific task

python lib/taskboard.py get --id 7
# Full details for one task
```

Task status state machine:
```
pending -> in_progress -> completed (terminal)
pending -> blocked
blocked -> pending
in_progress -> blocked
in_progress -> pending (reassignment)
```

Priority order for auto-claim: critical (0), high (1), medium (2), low (3).

Dependencies must be `completed` before a task can be claimed.

### Message Bus

```bash
python lib/message_bus.py send --from claude-lead --to gemini --type task --subject "Run tests" --body "Execute full test suite on /src/auth/"
# Send message. type: task|result|status|shutdown|chat|direct

python lib/message_bus.py send --from gemini --to claude-lead --type result --subject "Tests done" --body "All 142 tests passed" --metadata '{"task_id": "7"}'
# With JSON metadata

python lib/message_bus.py read --agent gemini
# Read unread messages (marks them read)

python lib/message_bus.py read --agent gemini --all
# Read all messages including already-read

python lib/message_bus.py watch --agent gemini
# Poll inbox for new messages (Ctrl-C to stop)

python lib/message_bus.py watch --agent gemini --interval 5
# Custom poll interval in seconds (default: 2.0)

python lib/message_bus.py drop --agent gemini --task-id 7 --content "## Results\nAll tests passed."
# Write result to outbox/ as outbox/7_gemini.md

python lib/message_bus.py drop --agent gemini --task-id 7 --content '{"status":"ok"}' --format json
# Write JSON result

python lib/message_bus.py drop --agent gemini --task-id 7 --content -
# Read content from stdin

python lib/message_bus.py collect
# Read all results from outbox/

python lib/message_bus.py collect --task-id 7
# Filter by task ID

python lib/message_bus.py clear --agent gemini
# Remove all messages and read markers from agent inbox
```

### Roster

```bash
python lib/roster.py list
# Full roster table with context window totals

python lib/roster.py online
# Online/busy agents only

python lib/roster.py register newtool --cli newtool-cli --model "model-name" --context 200000 --voice Beatking --role independent
# Register new agent or update existing

python lib/roster.py update gemini online
# Update status: online|offline|busy

python lib/roster.py deregister newtool
# Remove agent from roster

python lib/roster.py context
# Total context window tokens (online agents)
```

### Voice Router

```bash
python lib/voice_router.py speak gemini "Task complete, dropping results"
# Speak as agent via their assigned VOXXXTEND voice

python lib/voice_router.py list
# Show all agents with their voice and speak script

bin/speak_agent.sh gemini "Task complete"
# Shell wrapper — same thing
```

Voice rule: one sentence max, milestones only (start, completion, blocker). The VOXXXTEND broker queues speech — only one voice at a time.

### CLI Launcher

```bash
python lib/cli_launcher.py detect
# Which CLIs are installed and in PATH

python lib/cli_launcher.py launch gemini gemini-researcher "Audit /src/auth/ for security vulnerabilities"
# Launch CLI: <cli_name> <agent_name> <task>
# Writes task to inbox/{agent_name}/, runs launchers/launch_{cli}.sh

python lib/cli_launcher.py list
# All tracked agents + alive/dead status

python lib/cli_launcher.py kill gemini-researcher
# Terminate by agent name (SIGTERM)

python lib/cli_launcher.py tail gemini-researcher
# Last 50 lines of agent log

python lib/cli_launcher.py tail gemini-researcher 100
# Custom line count

python lib/cli_launcher.py cleanup
# Remove PID files for dead processes
```

### Activity Log

```bash
python lib/activity_log.py log --agent gemini --action "task_complete" --detail "Finished auth audit"
# Append event to activity_log.jsonl

python lib/activity_log.py log --agent gemini --action "task_failed" --detail "Rate limited" --level warn
# Level: info|warn|error

python lib/activity_log.py read
# Last 100 entries

python lib/activity_log.py read --limit 50
# Custom limit

python lib/activity_log.py tail
# Last 20 entries

python lib/activity_log.py tail --lines 50
```

### Bin Scripts

```bash
bin/dashboard.sh [--no-browser] [--port PORT]
# Start dashboard server and open browser

bin/launch_agents.sh
# Launch all agent listeners (claude-lead, gemini, qwen, codex) + ESCO companion

bin/launch_agents.sh star hawley jadakiss
# Launch specific agents by voice name or agent name

bin/launch_agents.sh --no-esco star hawley
# Skip ESCO companion

bin/killall_agents.sh
# Kill everything: listeners, audio, afplay, companion, clean PID files, set roster offline

bin/speak_agent.sh <agent_name> "message"
# Route speech through voice_router.py

bin/agent_listener.py claude-lead
# Watch inbox, pipe to Claude Code CLI, post response to dashboard

bin/agent_listener.py gemini --daemon
# Daemonize with PID file in .pids/

bin/agent_listener.py --all
# Launch listeners for all online agents
```

---

## Message Bus Protocol

### Message Format

```json
{
  "from": "claude-lead",
  "to": "gemini",
  "timestamp": "2026-03-17T09:00:00Z",
  "type": "task",
  "subject": "Brief description",
  "body": "Full task details",
  "metadata": {}
}
```

Valid types: `task`, `result`, `status`, `shutdown`, `chat`, `direct`

### File Naming

Inbox messages: `{YYYYMMDDTHHMMSSffffffZ}_{from_agent}.json`

Timestamp in filename provides natural sort order (chronological).

Read markers: `{same_name}.read` — a zero-byte file touched when the message is consumed. `watch` and `read` check for this marker before processing.

### Atomic Writes

Every write goes through `tempfile.mkstemp()` in the same directory, followed by `os.rename()`. On POSIX, rename within the same filesystem is atomic. No partial reads possible.

### File Locking

- `inbox/{agent}/.read_lock` — exclusive fcntl lock during inbox reads (prevents race conditions with concurrent consumers)
- `taskboard.json.lock` — shared (read) or exclusive (write) fcntl lock on all taskboard operations
- `activity_log.jsonl` — exclusive fcntl lock per append

### Result Files

Agents write completed work to `outbox/{task_id}_{agent_name}.{md|json}`.

`collect_results()` parses filenames to extract task_id and agent. Filtered reads by task_id supported.

---

## Voice System

Voice is routed through VOXXXTEND (`/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND`). Each agent has a unique speak script and voice character.

| Agent | Voice | Character |
|---|---|---|
| claude-lead | Star | Star Troi Torain — provocateur with substance |
| teammate-1 | Victoria | Teammate voice |
| teammate-2 | Bellucci | Teammate voice |
| teammate-3 | Ara | Teammate voice |
| teammate-4 | Gloria | Teammate voice |
| gemini | Hawley | Senate Chairman formality |
| qwen | Jadakiss | Jadakiss pitched down |
| codex | Sexoseed | Sexoseed (when credits available) |
| vibe | Busta | Busta Rhymes energy |
| opencode | Juiceman | OJ Da Juiceman |
| ollama | Beatking | Beatking |
| esco | Snoop | Snoop — laid-back local companion |

### Voice Queue Rule

One voice at a time. VOXXXTEND manages the TTS queue. Agents must not overlap. The `launch_agents.sh` script uses `VOXXXTEND_PLAYBACK_BACKEND=afplay` and a shared file lock (`.pids/.voice_lock`) to enforce this.

### ESCO Bridge

ESCO (`lib/esco_bridge.py`) polls VOXXXTEND's STT history at `http://127.0.0.1:5050/stt/history` every 3 seconds. New transcriptions are forwarded to `claude-lead`'s inbox as `chat` messages. This means voice commands spoken into ESCO reach Claude Code as actionable inbox messages.

State is tracked in `.esco_bridge_state` (last processed transcription count).

---

## Agent Lifecycle

### 1. Registration

Agent must exist in `roster.json`. Add manually or:

```bash
python lib/roster.py register myagent --cli myagent-cli --model "model-v1" --context 128000 --voice Beatking --role independent
```

### 2. Inbox Setup

```bash
mkdir inbox/myagent
```

The message bus creates this automatically on first send, but creating it explicitly is cleaner.

### 3. Task Assignment

```bash
# Create on task board
python lib/taskboard.py create --title "Do the thing" --priority high --owner myagent

# Send to agent inbox
python lib/message_bus.py send --from claude-lead --to myagent --type task --subject "Do the thing" --body "Full details here"

# Or do both at once via orchestrator
python lib/orchestrator.py assign myagent "Do the thing" "Full details here" high
```

### 4. Launch

```bash
python lib/cli_launcher.py launch myagent-cli myagent "Do the thing with full details"
```

This writes the task to `inbox/myagent/task_{timestamp}.md`, then runs `launchers/launch_myagent-cli.sh`. The launcher injects `templates/protocol_injection.md` which tells the agent where its inbox is, where to write results, how to update the task board, and how to speak.

### 5. Agent Execution

The agent:
1. Reads task from `inbox/{agent_name}/`
2. Executes work
3. Writes result to `outbox/{task_id}_{agent_name}.md`
4. Updates task board: `python lib/taskboard.py update --id N --status completed`
5. Speaks completion via VOXXXTEND

### 6. Collect Results

```bash
python lib/message_bus.py collect --task-id 7
# or
python lib/orchestrator.py collect --task-id 7
```

### 7. Shutdown

```bash
python lib/orchestrator.py shutdown myagent
```

Sends `shutdown` type message to inbox, then SIGTERM the process, then updates roster to offline.

---

## Adding a New CLI

Five steps:

**1. Create the launcher script**

```bash
# launchers/launch_mytool.sh
# Follow launch_gemini.sh pattern:
# - Accept: <agent_name> <task_file> [voice_script]
# - Read templates/protocol_injection.md
# - Substitute {agent_name}, {voice_script}, {task_content}
# - Launch CLI in background
# - Write PID JSON to .pids/{agent_name}.pid
# - Tail output to .pids/{agent_name}.log
```

**2. Add to CLI_REGISTRY in lib/cli_launcher.py**

```python
CLI_REGISTRY = {
    "claude-code": "claude",
    "gemini": "gemini",
    "qwen": "qwen",
    "codex": "codex",
    "mytool": "mytool",   # add here
}
```

**3. Add voice assignment to voices.json**

```json
"mytool": {
  "script": "/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/bin/speak_mytool.sh",
  "voice_name": "VoiceName",
  "description": "My tool description"
}
```

**4. Add roster entry to roster.json**

```json
"mytool": {
  "cli_type": "mytool",
  "model": "model-name",
  "context_window": 128000,
  "status": "offline",
  "voice": "VoiceName",
  "pid": null,
  "last_seen": null,
  "role": "independent"
}
```

**5. Create inbox directory**

```bash
mkdir inbox/mytool
```

---

## Protocol Injection Template

`templates/protocol_injection.md` is prepended to every agent's task at launch. It tells the agent:

- Where its inbox is (`inbox/{agent_name}/`)
- Where to write results (`outbox/`)
- How to format the result JSON
- How to update the task board
- How to call its voice script
- That it must work autonomously (no interactive input, no waiting)
- That `completed` status is terminal (never transitions out)

Template variables substituted at launch time: `{agent_name}`, `{voice_script}`, `{task_content}`.

---

## Implementation Notes

**Python version**: 3.11+ (uses `list[dict]`, `int | None` type hints).

**No pip dependencies**: Every library import is Python stdlib. The dashboard server uses `http.server`, `socketserver.ThreadingMixIn`, `json`, `threading`. The task board uses `fcntl`, `tempfile`, `contextlib`. Nothing to install.

**Concurrent access**: Multiple agents can read/write the task board simultaneously. The `locked_taskboard()` context manager uses `fcntl.LOCK_EX` for writes and `fcntl.LOCK_SH` for reads. The inbox uses `fcntl.LOCK_EX` on a `.read_lock` file per inbox directory. The activity log uses `fcntl.LOCK_EX` per append.

**Process tracking**: Each launched agent writes a JSON PID file to `.pids/{agent_name}.pid`. Format: `{"pid": N, "cli": "gemini", "agent": "gemini-researcher", "started_at": "...", "task_file": "..."}`. The launcher also tails agent stdout+stderr to `.pids/{agent_name}.log`.

**Rate limiting**: The Gemini launcher has built-in retry with exponential backoff (max 3 attempts, starting at 5s). Detects `429`, `rate limit`, `too many requests`, `quota` in output. Other launchers follow the same pattern.

**PWA**: The dashboard is installable as a Progressive Web App. `manifest.json`, `sw.js` (service worker), and icons (`icon-192.png`, `icon-512.png`) are all present. Works offline for cached views.

**Auth token**: Generated with `secrets.token_hex(32)` on first run, stored in `.auth_token` (chmod 600). Localhost is always permitted without a token. Remote access requires `Authorization: Bearer <token>`.

---

## Quick Start

```bash
# 1. Start the command center
bin/dashboard.sh

# 2. Check what's deployed
python lib/orchestrator.py status

# 3. Assign work to gemini
python lib/orchestrator.py assign gemini "Audit /src/auth/ for security vulnerabilities" "Focus on injection attacks and session management" high

# 4. Watch gemini's inbox in another terminal
python lib/message_bus.py watch --agent gemini

# 5. Collect results when done
python lib/orchestrator.py collect

# 6. Shut down gemini when finished
python lib/orchestrator.py shutdown gemini
```

---

## Project Location

```
/Users/sanchez3x/CODE/05_DEPLOYING/CARNALLSTAR3X/
```

VOXXXTEND (voice system):
```
/Users/sanchez3x/CODE/05_DEPLOYING/VOXXXTEND/
```
