#!/bin/bash
# SPEAK AGENT — Universal voice wrapper for ALLSTAR PROTOCOL
#
# Routes any agent's speech through the voice router.
# Usage: speak_agent.sh <agent_name> "message"
#
# Examples:
#   speak_agent.sh gemini "Task complete"
#   speak_agent.sh teammate-1 "Starting build"
#   speak_agent.sh claude-lead "Real talk, that code is trash"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROTOCOL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VOICE_ROUTER="$PROTOCOL_ROOT/lib/voice_router.py"

if [ $# -lt 2 ]; then
    echo "Usage: speak_agent.sh <agent_name> \"message\""
    echo ""
    echo "Available agents:"
    python3 "$VOICE_ROUTER" list 2>/dev/null | tail -n +3
    exit 1
fi

AGENT_NAME="$1"
shift
MESSAGE="$*"

exec python3 "$VOICE_ROUTER" speak "$AGENT_NAME" "$MESSAGE"
