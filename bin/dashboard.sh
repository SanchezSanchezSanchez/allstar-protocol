#!/usr/bin/env bash
# ALLSTAR Command Center — one-command monitoring launcher
#
# Starts the dashboard server and opens the browser.
# Usage: ./dashboard.sh [--no-browser] [--port PORT]
#
# Ctrl+C to stop everything.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROTOCOL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DASHBOARD_SERVER="$PROTOCOL_ROOT/lib/dashboard_server.py"
VOICE_NOTIFIER="$PROTOCOL_ROOT/lib/voice_notifier.py"

PORT="${ALLSTAR_DASHBOARD_PORT:-7777}"
OPEN_BROWSER=true

# Parse args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-browser) OPEN_BROWSER=false; shift ;;
        --port) PORT="$2"; shift 2 ;;
        -h|--help)
            echo "ALLSTAR Command Center"
            echo ""
            echo "Usage: dashboard.sh [--no-browser] [--port PORT]"
            echo ""
            echo "Options:"
            echo "  --no-browser    Don't auto-open browser"
            echo "  --port PORT     Server port (default: 7777, or ALLSTAR_DASHBOARD_PORT)"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Check dashboard server exists
if [ ! -f "$DASHBOARD_SERVER" ]; then
    echo "[dashboard] Waiting for dashboard_server.py (not yet built by teammate)"
    echo "[dashboard] Expected at: $DASHBOARD_SERVER"
    exit 1
fi

# Cleanup on exit
cleanup() {
    if [ -n "${SERVER_PID:-}" ]; then
        echo ""
        echo "[dashboard] Shutting down server (PID $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    # Voice notification on shutdown
    if [ -f "$VOICE_NOTIFIER" ]; then
        python3 "$VOICE_NOTIFIER" notify broadcast "Dashboard shut down" 2>/dev/null || true
    fi
    echo "[dashboard] Stopped."
}
trap cleanup EXIT INT TERM

# Launch server
echo "[dashboard] Starting ALLSTAR Command Center on port $PORT..."
python3 "$DASHBOARD_SERVER" --port "$PORT" &
SERVER_PID=$!

# Wait for server to be ready
sleep 2

# Verify server started
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[dashboard] Server failed to start."
    exit 1
fi

# Voice announcement
if [ -f "$VOICE_NOTIFIER" ]; then
    python3 "$VOICE_NOTIFIER" notify broadcast "Dashboard is live on port $PORT" &
fi

# Open browser
if [ "$OPEN_BROWSER" = true ]; then
    open "http://localhost:$PORT" 2>/dev/null || true
fi

echo "[dashboard] Running at http://localhost:$PORT (PID $SERVER_PID)"
echo "[dashboard] Press Ctrl+C to stop"
echo ""

# Wait for server process
wait "$SERVER_PID"
