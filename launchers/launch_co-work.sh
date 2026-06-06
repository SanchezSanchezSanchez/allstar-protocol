#!/usr/bin/env bash
# ALLSTAR Protocol — Claude Desktop (Co-Work) Launcher
# Claude Desktop has filesystem access via MCP — reads inbox directly.
# This launcher opens Claude Desktop and writes the task to inbox.
set -euo pipefail

AGENT_NAME="${1:?Usage: launch_co-work.sh <agent_name> <task_file_path> [voice_script]}"
TASK_FILE="${2:?Usage: launch_co-work.sh <agent_name> <task_file_path> [voice_script]}"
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

# Write combined protocol + task to inbox for Co-Work to read
INBOX_DIR="${BASE_DIR}/inbox/${AGENT_NAME}"
mkdir -p "$INBOX_DIR"
PROTOCOL_FILE="${INBOX_DIR}/protocol_task_$(date -u +%Y%m%d_%H%M%S).md"
printf '%s\n\n---\n\n%s' "$PROTOCOL" "$TASK_CONTENT" > "$PROTOCOL_FILE"

# Open Claude Desktop app
open -a "Claude" 2>/dev/null || echo "[ALLSTAR] Claude Desktop not found — open manually"

# Track as launched (no PID since it's a desktop app, use 0)
printf '{"pid":0,"cli":"%s","agent":"%s","started_at":"%s","task_file":"%s","note":"desktop app — no PID tracking"}\n' \
  "claude-desktop" "$AGENT_NAME" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TASK_FILE" \
  > "${PIDS_DIR}/${AGENT_NAME}.pid"

echo "[ALLSTAR] Claude Desktop Co-Work agent '$AGENT_NAME' launched"
echo "[ALLSTAR] Task written to: $PROTOCOL_FILE"
echo "[ALLSTAR] Co-Work reads inbox at: $INBOX_DIR"

# Speak launch status if voice available
if [[ -n "$VOICE_SCRIPT" && -x "$VOICE_SCRIPT" ]]; then
    "$VOICE_SCRIPT" "Co-Work agent $AGENT_NAME is online" &
fi
