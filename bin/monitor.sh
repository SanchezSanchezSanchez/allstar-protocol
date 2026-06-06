#!/usr/bin/env bash
# ALLSTAR Protocol — Terminal Live Monitor
# Shows roster + tasks + last 10 activity log entries
# Usage: ./bin/monitor.sh
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROSTER="${BASE_DIR}/roster.json"
TASKBOARD="${BASE_DIR}/taskboard.json"
ACTIVITY_LOG="${BASE_DIR}/activity_log.jsonl"

show_status() {
    clear
    echo "═══════════════════════════════════════════════════════════════"
    echo "  ALLSTAR PROTOCOL — Live Monitor  $(date '+%H:%M:%S')"
    echo "═══════════════════════════════════════════════════════════════"

    # ── Roster ──
    echo ""
    echo "┌─ ROSTER ─────────────────────────────────────────────────────"
    if [[ -f "$ROSTER" ]]; then
        python3 -c "
import json, sys
with open('$ROSTER') as f:
    data = json.load(f)
agents = data.get('agents', {})
if not agents:
    print('  (no agents)')
else:
    for name, a in sorted(agents.items()):
        icon = {'online': '●', 'busy': '◉', 'offline': '○'}.get(a['status'], '?')
        ctx = f\"{a['context_window']:,}\"
        print(f'  {icon} {name:<16} {a[\"cli_type\"]:<12} {a[\"status\"]:<8} {ctx:>10} tokens')
    online = [a for a in agents.values() if a['status'] in ('online', 'busy')]
    total = sum(a['context_window'] for a in online)
    print(f'  ── {len(online)}/{len(agents)} online | {total:,} total tokens')
" 2>/dev/null || echo "  (roster unavailable)"
    else
        echo "  (no roster file)"
    fi

    # ── Tasks ──
    echo ""
    echo "┌─ TASKS ──────────────────────────────────────────────────────"
    if [[ -f "$TASKBOARD" ]]; then
        python3 -c "
import json
with open('$TASKBOARD') as f:
    data = json.load(f)
tasks = data.get('tasks', [])
if not tasks:
    print('  (no tasks)')
else:
    icons = {'pending': '○', 'in_progress': '◉', 'completed': '✓', 'blocked': '✗'}
    for t in tasks:
        icon = icons.get(t['status'], '?')
        owner = t.get('owner', '')
        owner_str = f' [{owner}]' if owner else ''
        print(f\"  {icon} [{t['task_id']}] {t['title'][:50]}{owner_str}\")
    by_status = {}
    for t in tasks:
        by_status[t['status']] = by_status.get(t['status'], 0) + 1
    parts = [f'{s}: {c}' for s, c in sorted(by_status.items())]
    print(f'  ── {\" | \".join(parts)}')
" 2>/dev/null || echo "  (taskboard unavailable)"
    else
        echo "  (no taskboard file)"
    fi

    # ── Activity Log (last 10) ──
    echo ""
    echo "┌─ ACTIVITY (last 10) ─────────────────────────────────────────"
    if [[ -f "$ACTIVITY_LOG" ]]; then
        tail -10 "$ACTIVITY_LOG" | python3 -c "
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        e = json.loads(line)
        ts = e.get('timestamp', '?')
        if 'T' in ts:
            ts = ts.split('T')[1][:8]
        agent = e.get('agent', '?')
        event = e.get('event', '?')
        detail = e.get('detail', '')
        print(f'  {ts}  {agent:<16} {event:<20} {detail[:40]}')
    except json.JSONDecodeError:
        continue
" 2>/dev/null || echo "  (log parse error)"
    else
        echo "  (no activity log yet)"
    fi

    echo ""
    echo "═══════════════════════════════════════════════════════════════"
}

# If watch is available, use it for auto-refresh
if command -v watch &>/dev/null; then
    export -f show_status
    export BASE_DIR ROSTER TASKBOARD ACTIVITY_LOG
    watch -n 2 -t bash -c 'show_status'
else
    # Fallback: manual loop
    while true; do
        show_status
        sleep 2
    done
fi
