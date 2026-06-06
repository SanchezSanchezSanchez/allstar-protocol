#!/usr/bin/env bash
# ALLSTAR Protocol — Qwen CLI Launcher
# Flags: qwen "prompt" --approval-mode yolo (positional arg, -p deprecated)
# NOTE: Qwen does NOT support --append-system-prompt.
#       Protocol is prepended into the prompt text.
set -euo pipefail

AGENT_NAME="${1:?Usage: launch_qwen.sh <agent_name> <task_file_path> [voice_script]}"
TASK_FILE="${2:?Usage: launch_qwen.sh <agent_name> <task_file_path> [voice_script]}"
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

# Write combined prompt (protocol + task) to temp file
PROMPT_FILE=$(mktemp /tmp/allstar_prompt_XXXXXXXX)
printf '%s\n\n---\n\n%s' "$PROTOCOL" "$TASK_CONTENT" > "$PROMPT_FILE"

# Write self-contained launcher script
LAUNCH_SCRIPT=$(mktemp /tmp/allstar_launch_XXXXXXXX)
cat > "$LAUNCH_SCRIPT" << 'LAUNCHER_EOF'
#!/bin/bash
qwen "$(cat PROMPT_PLACEHOLDER)" --approval-mode yolo \
  2>&1 | tee "LOG_PLACEHOLDER"
rm -f "PROMPT_PLACEHOLDER" "$0"
LAUNCHER_EOF

sed -i '' \
  "s|PROMPT_PLACEHOLDER|$PROMPT_FILE|g; s|LOG_PLACEHOLDER|${PIDS_DIR}/${AGENT_NAME}.log|g" \
  "$LAUNCH_SCRIPT"
chmod +x "$LAUNCH_SCRIPT"

# Launch in background
bash "$LAUNCH_SCRIPT" &
PID=$!

# Track PID with printf (safe JSON)
printf '{"pid":%d,"cli":"%s","agent":"%s","started_at":"%s","task_file":"%s"}\n' \
  "$PID" "qwen" "$AGENT_NAME" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TASK_FILE" \
  > "${PIDS_DIR}/${AGENT_NAME}.pid"

echo "[ALLSTAR] Qwen agent '$AGENT_NAME' launched (PID $PID)"

if [[ -n "$VOICE_SCRIPT" && -x "$VOICE_SCRIPT" ]]; then
    "$VOICE_SCRIPT" "Qwen agent $AGENT_NAME launched" &
fi
