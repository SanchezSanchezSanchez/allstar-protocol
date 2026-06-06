#!/usr/bin/env python3
"""Voice Router — routes agent speech to VOXXXTEND speak scripts.

Usage:
    python voice_router.py speak <agent_name> "message"
    python voice_router.py list
    python voice_router.py voices
"""

import json
import subprocess
import sys
from pathlib import Path

PROTOCOL_ROOT = Path(__file__).resolve().parent.parent
VOICES_FILE = PROTOCOL_ROOT / "voices.json"


def load_voices() -> dict:
    """Load voice mappings from voices.json."""
    with open(VOICES_FILE) as f:
        data = json.load(f)
    return data["voices"]


def speak(agent_name: str, message: str) -> bool:
    """Route a message to the correct VOXXXTEND speak script.

    Returns True if speech was dispatched successfully.
    """
    voices = load_voices()

    if agent_name not in voices:
        print(f"[voice_router] Unknown agent: {agent_name}", file=sys.stderr)
        print(f"[voice_router] Known agents: {', '.join(sorted(voices.keys()))}", file=sys.stderr)
        return False

    script = voices[agent_name]["script"]
    script_path = Path(script)

    if not script_path.exists():
        print(f"[voice_router] Script not found: {script}", file=sys.stderr)
        return False

    if not script_path.stat().st_mode & 0o111:
        print(f"[voice_router] Script not executable: {script}", file=sys.stderr)
        return False

    try:
        result = subprocess.run(
            [str(script_path), message],
            capture_output=False,
            timeout=60,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"[voice_router] Speech timed out for {agent_name}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"[voice_router] Error speaking as {agent_name}: {e}", file=sys.stderr)
        return False


def list_voices() -> dict:
    """Return the full voice registry."""
    return load_voices()


def get_voice_name(agent_name: str) -> str | None:
    """Get the voice name for an agent."""
    voices = load_voices()
    entry = voices.get(agent_name)
    return entry["voice_name"] if entry else None


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "speak":
        if len(sys.argv) < 4:
            print("Usage: voice_router.py speak <agent_name> \"message\"", file=sys.stderr)
            sys.exit(1)
        agent = sys.argv[2]
        message = " ".join(sys.argv[3:])
        ok = speak(agent, message)
        sys.exit(0 if ok else 1)

    elif cmd in ("list", "voices"):
        voices = list_voices()
        print(f"{'Agent':<16} {'Voice':<16} {'Script'}")
        print("-" * 70)
        for name, info in sorted(voices.items()):
            script_basename = Path(info["script"]).name
            print(f"{name:<16} {info['voice_name']:<16} {script_basename}")

    else:
        print(f"Unknown command: {cmd}", file=sys.stderr)
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
