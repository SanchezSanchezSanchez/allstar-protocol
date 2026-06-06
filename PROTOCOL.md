# ALLSTAR PROTOCOL — Universal Multi-CLI Team Coordination

## Overview

The ALLSTAR Protocol enables coordination between ANY AI CLI tool through a shared filesystem-based communication layer. Claude Code acts as the orchestrator; external CLIs (Gemini, Qwen, Vibe, OpenCode, Codex) participate as autonomous agents following this protocol.

## Architecture

```
CARNALLSTAR3X/
├── taskboard.json          # Shared task state (fcntl-locked)
├── voices.json             # Agent → VOXXXTEND voice mapping
├── roster.json             # Full team roster + context windows
├── inbox/{agent}/          # Per-agent message directories
├── outbox/                 # Completed work results
├── launchers/              # CLI-specific launch scripts
├── templates/              # Protocol injection + message templates
├── lib/                    # Python engines (taskboard, message_bus, cli_launcher, voice_router, roster, orchestrator)
├── bin/                    # Universal wrapper scripts
├── .pids/                  # PID tracking for background agents
└── PROTOCOL.md             # This file
```

## Agent Lifecycle

### 1. Registration
Before an agent can participate, it must be in `roster.json`:
```bash
python lib/roster.py register gemini --cli gemini-cli --model gemini-2.5-pro --context 1000000 --voice Hawley
```

### 2. Task Assignment
The orchestrator creates a task and writes it to the agent's inbox:
```bash
# Create task on the board
python lib/taskboard.py create --title "Audit auth module" --priority high --owner gemini

# Send task details to agent's inbox
python lib/message_bus.py send --from claude-lead --to gemini --type task --subject "Audit auth module" --body "Review /src/auth/ for security issues"
```

### 3. Agent Launch
External CLIs are launched via their launcher script with protocol injection:
```bash
python lib/cli_launcher.py launch gemini "Audit the auth module for security issues"
```
The launcher injects `templates/protocol_injection.md` which tells the agent:
- Where its inbox is
- Where to write results
- How to update the task board
- How to speak via VOXXXTEND

### 4. Work Execution
The agent:
1. Reads its task from `inbox/{agent_name}/`
2. Executes the work autonomously
3. Writes results to `outbox/{task_id}_{agent_name}.md`
4. Speaks status via its assigned VOXXXTEND voice

### 5. Result Collection
The orchestrator collects results:
```bash
python lib/message_bus.py collect --task-id 42
```

### 6. Shutdown
Graceful shutdown via message:
```bash
python lib/message_bus.py send --from claude-lead --to gemini --type shutdown --subject "Mission complete" --body "Wrap up and exit"
```

## Task Board Rules

### Status Transitions
```
pending → in_progress → completed
pending → blocked
blocked → pending
in_progress → blocked
in_progress → pending (reassignment)
completed is TERMINAL — no transitions out
```

### Priority Order
1. `critical` — do immediately, block everything else
2. `high` — do next
3. `medium` — normal queue
4. `low` — when nothing else is pending

### Claiming
- Agents claim tasks with `python lib/taskboard.py claim --agent gemini`
- Auto-claim picks highest-priority unclaimed pending task
- Dependencies must be completed before a task can be claimed
- File locking prevents race conditions

## Message Bus Rules

### Message Types
| Type | When |
|------|------|
| `task` | Assigning work to an agent |
| `result` | Agent reporting completed work |
| `status` | Agent reporting progress/blockers |
| `shutdown` | Requesting agent to stop |

### Message Format
```json
{
  "from": "claude-lead",
  "to": "gemini",
  "timestamp": "2026-03-14T06:30:00Z",
  "type": "task",
  "subject": "Brief description",
  "body": "Full task details",
  "metadata": {}
}
```

### Atomic Writes
All messages are written atomically (tempfile + os.rename) to prevent partial reads. NEVER write directly to the final path.

## Voice Protocol

### Queue Discipline
**ONE voice at a time.** The VOXXXTEND broker manages the TTS queue. Agents should:
- Keep voice messages SHORT (one sentence, max two)
- Speak only at milestones: start, completion, blockers
- NOT speak during routine processing

### Voice Assignments
See `voices.json` for the full mapping. Each agent has a unique voice character.

## Error Handling

### Task Board Locked
If `fcntl.flock()` blocks for more than 5 seconds, skip the update and retry after completing the current work unit.

### Voice Script Fails
Log to stderr and continue working. Voice is nice-to-have, not blocking.

### Agent Crashes
- PID tracking in `.pids/` detects dead processes
- `python lib/cli_launcher.py cleanup` removes dead PID files
- Orchestrator can reassign the task

### Inbox Unreadable
If an agent can't read its inbox, write an error status to the task board and exit.

## CLI Reference

| CLI | Binary | Launch Flag | Auto-Approve |
|-----|--------|-------------|-------------|
| Gemini | `gemini` | `-p "prompt"` | `-y` |
| Qwen | `qwen` | `-p "prompt"` | `-y` |
| Vibe | `vibe` | `-p "prompt"` | auto in -p mode |
| OpenCode | `opencode` | `run "prompt"` | auto |
| Codex | `codex` | `exec "prompt"` | auto |

## Adding a New CLI

1. Create `launchers/launch_{name}.sh` following existing patterns
2. Add entry to `CLI_REGISTRY` in `lib/cli_launcher.py`
3. Add voice assignment to `voices.json`
4. Add roster entry to `roster.json`
5. Create inbox directory: `mkdir inbox/{name}`
