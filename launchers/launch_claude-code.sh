#!/usr/bin/env bash
# ALLSTAR Protocol — Claude Code Launcher
#
# Launches Claude Code as a background agent in a tmux session.
# Uses a temp launcher script to avoid triple-nested shell quoting.
#
# Usage: launch_claude_code.sh <agent_name> <task_file_path> [voice_script]

set -euo pipefail

AGENT_NAME="${1:?Usage: launch_claude_code.sh <agent_name> <task_file_path> [voice_script]}"
TASK_FILE="${2:?Usage: launch_claude_code.sh <agent_name> <task_file_path> [voice_script]}"
VOICE_SCRIPT="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
TEMPLATE="${BASE_DIR}/templates/protocol_injection.md"
PIDS_DIR="${BASE_DIR}/.pids"
mkdir -p "$PIDS_DIR"

# Read and render protocol template
TASK_CONTENT="$(cat "$TASK_FILE")"
PROTOCOL="$(cat "$TEMPLATE")"
PROTOCOL="${PROTOCOL//\{agent_name\}/$AGENT_NAME}"
PROTOCOL="${PROTOCOL//\{voice_script\}/${VOICE_SCRIPT:-none}}"
PROTOCOL="${PROTOCOL//\{task_content\}/$TASK_CONTENT}"

# Session name for tmux
TMUX_SESSION="allstar-${AGENT_NAME}"

# Kill existing session if one exists
tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true

# Determine model based on agent role
MODEL="sonnet"
if [[ "$AGENT_NAME" == *"lead"* ]] || [[ "$AGENT_NAME" == *"architect"* ]]; then
    MODEL="opus"
fi

# Write protocol and task to temp files (avoids quoting hell)
PROTOCOL_FILE=$(mktemp /tmp/allstar_proto_XXXXXXXX)
TASK_FILE_COPY=$(mktemp /tmp/allstar_task_XXXXXXXX)
printf '%s' "$PROTOCOL" > "$PROTOCOL_FILE"
cp "$TASK_FILE" "$TASK_FILE_COPY"

# Write a self-contained launcher script (ZERO nesting in tmux)
LAUNCH_SCRIPT=$(mktemp /tmp/allstar_launch_XXXXXXXX)
cat > "$LAUNCH_SCRIPT" << 'LAUNCHER_EOF'
#!/bin/bash
claude --dangerously-skip-permissions --model MODEL_PLACEHOLDER \
  -n "allstar-AGENT_PLACEHOLDER" \
  --append-system-prompt "$(cat PROTO_PLACEHOLDER)" \
  "$(cat TASK_PLACEHOLDER)" \
  2>&1 | tee "LOG_PLACEHOLDER"
rm -f "PROTO_PLACEHOLDER" "TASK_PLACEHOLDER" "$0"
LAUNCHER_EOF

# Replace placeholders via sed (avoids quoting issues in heredoc)
sed -i '' \
  "s|MODEL_PLACEHOLDER|$MODEL|g; s|AGENT_PLACEHOLDER|$AGENT_NAME|g; s|PROTO_PLACEHOLDER|$PROTOCOL_FILE|g; s|TASK_PLACEHOLDER|$TASK_FILE_COPY|g; s|LOG_PLACEHOLDER|${PIDS_DIR}/${AGENT_NAME}.log|g" \
  "$LAUNCH_SCRIPT"
chmod +x "$LAUNCH_SCRIPT"

# Launch in tmux — executes the script file, no quoting needed
tmux new-session -d -s "$TMUX_SESSION" -x 200 -y 50 "$LAUNCH_SCRIPT"

# Track PID — use tmux pane PID, not shell script PID ($$)
# $$ is the launcher script's own PID which exits immediately after tmux starts.
# tmux list-panes gives the actual shell PID running inside the session.
TMUX_PID=$(tmux list-panes -t "$TMUX_SESSION" -F "#{pane_pid}" 2>/dev/null | head -1)
TMUX_PID="${TMUX_PID:-0}"
printf '{"pid":%d,"cli":"%s","agent":"%s","started_at":"%s","task_file":"%s","tmux_session":"%s","model":"%s"}\n' \
  "$TMUX_PID" "claude-code" "$AGENT_NAME" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TASK_FILE" "$TMUX_SESSION" "$MODEL" \
  > "${PIDS_DIR}/${AGENT_NAME}.pid"

echo "[ALLSTAR] Claude Code agent '$AGENT_NAME' launched in tmux session '$TMUX_SESSION' (model: $MODEL)"

# Speak launch status if voice available
if [[ -n "$VOICE_SCRIPT" && -x "$VOICE_SCRIPT" ]]; then
    "$VOICE_SCRIPT" "Claude Code agent $AGENT_NAME launched" &
fi
