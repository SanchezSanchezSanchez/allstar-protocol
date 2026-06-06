#!/usr/bin/env bash
# ALLSTAR Protocol — Gemini CLI Launcher
# Flags: gemini -p "prompt" --approval-mode yolo
# NOTE: Gemini does NOT support --append-system-prompt.
#       Protocol is prepended into the prompt text.
set -euo pipefail

# Load Gemini API key from secure vault if not already set
if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  KEY_FILE="$HOME/.sanchez-control/secure-keys/sanchez_secure_gemini_api_key"
  if [[ -r "$KEY_FILE" ]]; then
    export GEMINI_API_KEY="$(cat "$KEY_FILE")"
  else
    echo "[ALLSTAR] ERROR: GEMINI_API_KEY not set and $KEY_FILE not readable" >&2
    exit 1
  fi
fi

AGENT_NAME="${1:?Usage: launch_gemini.sh <agent_name> <task_file_path> [voice_script]}"
TASK_FILE="${2:?Usage: launch_gemini.sh <agent_name> <task_file_path> [voice_script]}"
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

# Write self-contained launcher script with retry-backoff
LAUNCH_SCRIPT=$(mktemp /tmp/allstar_launch_XXXXXXXX)
cat > "$LAUNCH_SCRIPT" << 'LAUNCHER_EOF'
#!/bin/bash
export GEMINI_API_KEY="GEMINI_KEY_PLACEHOLDER"
MAX_RETRIES=3
BACKOFF=5
for attempt in $(seq 1 $MAX_RETRIES); do
  gemini -p "$(cat PROMPT_PLACEHOLDER)" --approval-mode yolo \
    2>&1 | tee "LOG_PLACEHOLDER"
  EXIT_CODE=${PIPESTATUS[0]}
  if [ $EXIT_CODE -eq 0 ]; then
    break
  fi
  # Check if last lines contain rate-limit indicators
  if tail -5 "LOG_PLACEHOLDER" | grep -qi "429\|rate.limit\|too many requests\|quota"; then
    echo "[ALLSTAR] Rate limited (attempt $attempt/$MAX_RETRIES). Backing off ${BACKOFF}s..." | tee -a "LOG_PLACEHOLDER"
    sleep $BACKOFF
    BACKOFF=$((BACKOFF * 2))
  else
    echo "[ALLSTAR] Gemini exited with code $EXIT_CODE (not rate-limited). No retry." | tee -a "LOG_PLACEHOLDER"
    break
  fi
done
rm -f "PROMPT_PLACEHOLDER" "$0"
LAUNCHER_EOF

sed -i '' \
  "s|GEMINI_KEY_PLACEHOLDER|${GEMINI_API_KEY}|g; s|PROMPT_PLACEHOLDER|$PROMPT_FILE|g; s|LOG_PLACEHOLDER|${PIDS_DIR}/${AGENT_NAME}.log|g" \
  "$LAUNCH_SCRIPT"
chmod +x "$LAUNCH_SCRIPT"

# Launch in background
bash "$LAUNCH_SCRIPT" &
PID=$!

# Track PID with printf (safe JSON)
printf '{"pid":%d,"cli":"%s","agent":"%s","started_at":"%s","task_file":"%s"}\n' \
  "$PID" "gemini" "$AGENT_NAME" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TASK_FILE" \
  > "${PIDS_DIR}/${AGENT_NAME}.pid"

echo "[ALLSTAR] Gemini agent '$AGENT_NAME' launched (PID $PID)"

# Speak launch status if voice available
if [[ -n "$VOICE_SCRIPT" && -x "$VOICE_SCRIPT" ]]; then
    "$VOICE_SCRIPT" "Gemini agent $AGENT_NAME launched" &
fi
