#!/bin/bash
# ALLSTAR PROTOCOL — Kill ALL agents, listeners, companion, and orphan audio
# This is the REAL kill-all. Leaves nothing behind.

echo "🔪 KILLING ALL ALLSTAR AGENTS..."

# 1. Kill speak_client processes FIRST (stops audio immediately)
pkill -9 -f "speak_client" 2>/dev/null && echo "  Killed speak_client processes" || true

# 2. Kill afplay (stops any playing audio)
pkill -f "afplay" 2>/dev/null && echo "  Killed afplay" || true

# 3. Kill all agent listeners
pkill -9 -f "agent_listener" 2>/dev/null && echo "  Killed agent listeners" || true

# 4. Kill ESCO listener
pkill -9 -f "esco_listener" 2>/dev/null && echo "  Killed ESCO listener" || true

# 5. Kill companion
pkill -9 -f "start_companion" 2>/dev/null && echo "  Killed companion" || true

# 6. Kill dashboard responder if running
pkill -9 -f "dashboard_responder" 2>/dev/null && echo "  Killed responder" || true

# 7. Clean ALL PID files
ALLSTAR_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rm -f "$ALLSTAR_ROOT"/.pids/listener_*.pid
rm -f "$ALLSTAR_ROOT"/.pids/responder.pid
rm -f /tmp/voxxxtend_companion.pid
rm -f "$HOME/CODE/05_DEPLOYING/VOXXXTEND/cache/handsfree.pid"
echo "  Cleaned PID files"

# 8. Set all agents offline in roster
if curl -s -o /dev/null -w "%{http_code}" http://localhost:7777/api/status --max-time 1 2>/dev/null | grep -q 200; then
    for agent in claude-lead teammate-1 teammate-2 teammate-3 teammate-4 gemini qwen codex esco; do
        curl -s -X POST "http://localhost:7777/agents/$agent/update" \
            -H "Content-Type: application/json" \
            -d '{"status":"offline"}' --max-time 1 > /dev/null 2>&1
    done
    echo "  Set all agents offline in roster"
fi

sleep 1

# 9. Final verification
REMAINING=$(pgrep -c -f "speak_client|agent_listener|esco_listener|start_companion" 2>/dev/null || echo "0")
if [ "$REMAINING" = "0" ]; then
    echo "✅ ALL CLEAN — zero processes remaining"
else
    echo "⚠️  $REMAINING processes still running — force killing..."
    pkill -9 -f "speak_client|agent_listener|esco_listener|start_companion" 2>/dev/null
fi
