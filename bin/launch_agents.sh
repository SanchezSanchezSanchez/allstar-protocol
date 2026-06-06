#!/bin/bash
# ALLSTAR PROTOCOL — Launch specified agents with proper voice queuing
#
# Usage:
#   launch_agents.sh                      # Launch all (Star, Hawley, Jadakiss, Sexoseed, ESCO)
#   launch_agents.sh star hawley jadakiss # Launch specific agents
#   launch_agents.sh --no-esco star       # Launch without ESCO companion
#
# All agents use:
#   - --direct mode (bypass VOXXXTEND broker)
#   - VOXXXTEND_PLAYBACK_BACKEND=afplay (no sounddevice overlap)
#   - Shared file lock (.pids/.voice_lock)

set -euo pipefail

ALLSTAR_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VX_ROOT="$HOME/CODE/05_DEPLOYING/VOXXXTEND"
VX_PYTHON="$VX_ROOT/venv/bin/python"

# Kill any existing agents first
echo "🧹 Cleaning existing agents..."
bash "$ALLSTAR_ROOT/bin/killall_agents.sh" 2>/dev/null
sleep 2

# Parse args
LAUNCH_ESCO=true
AGENTS=()

for arg in "$@"; do
    case "$arg" in
        --no-esco) LAUNCH_ESCO=false ;;
        star|claude-lead) AGENTS+=("claude-lead") ;;
        hawley|gemini) AGENTS+=("gemini") ;;
        jadakiss|qwen) AGENTS+=("qwen") ;;
        sexoseed|codex) AGENTS+=("codex") ;;
        esco) LAUNCH_ESCO=true ;;
        *) echo "Unknown agent: $arg" ;;
    esac
done

# Default: launch all CLI agents
if [ ${#AGENTS[@]} -eq 0 ]; then
    AGENTS=("claude-lead" "gemini" "qwen" "codex")
fi

# Export env vars for ALL child processes
export VOXXXTEND_PLAYBACK_BACKEND=afplay

echo "🚀 Launching agents: ${AGENTS[*]}"
[ "$LAUNCH_ESCO" = true ] && echo "🎙️ ESCO companion: YES" || echo "🎙️ ESCO companion: NO"
echo ""

# Launch ESCO companion first (needs brain load time)
if [ "$LAUNCH_ESCO" = true ]; then
    echo "[ESCO] Launching companion..."
    curl -s http://localhost:7777/api/esco/toggle > /dev/null 2>&1
    sleep 2

    echo "[ESCO] Launching text listener..."
    VOXXXTEND_ROOT="$VX_ROOT" \
    PYTHONPATH="$VX_ROOT:$ALLSTAR_ROOT/lib" \
    PYTHONUNBUFFERED=1 \
    VOXXXTEND_PLAYBACK_BACKEND=afplay \
        "$VX_PYTHON" -u "$ALLSTAR_ROOT/bin/esco_listener.py" --daemon \
        > "$ALLSTAR_ROOT/.pids/listener_esco.log" 2>&1 &
fi

# Launch CLI agent listeners (staggered to avoid voice lock contention on startup)
for agent in "${AGENTS[@]}"; do
    echo "[$agent] Launching listener..."
    VOXXXTEND_PLAYBACK_BACKEND=afplay \
        python3 "$ALLSTAR_ROOT/bin/agent_listener.py" "$agent" --daemon \
        > "$ALLSTAR_ROOT/.pids/listener_${agent}.log" 2>&1 &
    sleep 2
done

# Wait for brain to load (ESCO takes ~10s)
if [ "$LAUNCH_ESCO" = true ]; then
    echo ""
    echo "⏳ Waiting for ESCO brain to load..."
    sleep 12
fi

# Status check
echo ""
echo "=== AGENT STATUS ==="
for agent in "${AGENTS[@]}"; do
    PID_FILE="$ALLSTAR_ROOT/.pids/listener_${agent}.pid"
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "  ✅ $agent (PID $(cat "$PID_FILE"))"
    else
        echo "  ❌ $agent FAILED"
    fi
done

if [ "$LAUNCH_ESCO" = true ]; then
    PID_FILE="$ALLSTAR_ROOT/.pids/listener_esco.pid"
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "  ✅ esco (PID $(cat "$PID_FILE"))"
    else
        echo "  ❌ esco FAILED"
    fi
    pgrep -f "start_companion" > /dev/null 2>&1 && echo "  ✅ companion (voice/STT)" || echo "  ❌ companion FAILED"
fi

echo ""
echo "✅ Launch complete. All voices use afplay + file lock (zero overlap)."
