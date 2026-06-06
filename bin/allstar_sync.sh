#!/bin/bash
# ALLSTAR PROTOCOL — Lead Sync Heartbeat
#
# One-shot script that syncs Claude Code's state to the ALLSTAR dashboard.
# Call this at session start and between major operations.
#
# Actions:
#   1. Set claude-lead status to online
#   2. Check inbox for pending commands
#   3. Report roster summary
#
# Usage:
#   bash allstar_sync.sh
#   bash allstar_sync.sh --quiet   (suppress voice)

set -euo pipefail

PROTOCOL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DASHBOARD="http://localhost:7777"
QUIET="${1:-}"

# ── 1. Set claude-lead online ──────────────────────────────────
echo "=== ALLSTAR SYNC ==="
echo ""

HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" \
    -X POST "${DASHBOARD}/agents/claude-lead/update" \
    -H "Content-Type: application/json" \
    -d '{"status": "online"}' \
    --max-time 2 2>/dev/null || echo "000")

if [ "$HTTP_CODE" = "200" ]; then
    echo "[✓] claude-lead set ONLINE in roster"
else
    echo "[✗] Dashboard unreachable (HTTP $HTTP_CODE)"
    echo "    Is dashboard_server.py running on port 7777?"
    exit 1
fi

# ── 2. Check inbox ────────────────────────────────────────────
echo ""
echo "--- INBOX ---"
python3 "${PROTOCOL_ROOT}/bin/check_lead_inbox.py"

# ── 3. Roster summary ─────────────────────────────────────────
echo ""
echo "--- ROSTER ---"
STATUS_JSON=$(curl -s "${DASHBOARD}/api/status" --max-time 2 2>/dev/null || echo '{}')

AGENTS_ONLINE=$(echo "$STATUS_JSON" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('agents_online',0))" 2>/dev/null || echo "?")
AGENTS_TOTAL=$(echo "$STATUS_JSON" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('agents_total',0))" 2>/dev/null || echo "?")
TOTAL_CTX=$(echo "$STATUS_JSON" | python3 -c "import sys,json; d=json.load(sys.stdin); print(f\"{d.get('total_context',0):,}\")" 2>/dev/null || echo "?")
TASKS=$(echo "$STATUS_JSON" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('tasks_total',0))" 2>/dev/null || echo "?")

echo "  Agents: ${AGENTS_ONLINE}/${AGENTS_TOTAL} online"
echo "  Context: ${TOTAL_CTX} tokens"
echo "  Tasks: ${TASKS}"

# ── 4. Voice announcement (optional) ──────────────────────────
if [ "$QUIET" != "--quiet" ]; then
    SPEAK_SCRIPT="${HOME}/CODE/05_DEPLOYING/VOXXXTEND/bin/speak_code.sh"
    if [ -x "$SPEAK_SCRIPT" ]; then
        "$SPEAK_SCRIPT" "Synced with dashboard. ${AGENTS_ONLINE} of ${AGENTS_TOTAL} agents online. ${TASKS} tasks." &
    fi
fi

echo ""
echo "=== SYNC COMPLETE ==="
