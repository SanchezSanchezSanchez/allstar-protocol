#!/usr/bin/env python3
"""TTS Worker — Dispatch voice synthesis requests to VOXXXTEND.

Routes text-to-speech requests for CARNALLSTAR3X agents to the correct
VOXXXTEND speak scripts. Provides both a programmatic dispatch() API
and a CLI interface that reads JSON from stdin.

Usage (CLI):
    echo '{"text":"Hello","voice":"qwen"}' | python bin/tts_worker.py

Usage (Programmatic):
    from tts_worker import dispatch
    result = dispatch(text="Hello world", voice="qwen")
    # {"status": "ok", "voice": "Jadakiss", "text": "Hello world"}
"""
import json
import os
import subprocess
import sys
from pathlib import Path

PROTOCOL_ROOT = Path(__file__).resolve().parent.parent
VOXXXTEND_ROOT = Path(os.environ.get(
    "VOXXXTEND_ROOT",
    str(Path.home() / "CODE" / "05_DEPLOYING" / "VOXXXTEND")
))

# Agent name → VOXXXTEND voice identity and script mapping
VOICE_MAP = {
    "qwen": {"voice": "Jadakiss", "script": "speak_qwen.sh", "voice_ref": "Jadakiss_English_pitched_down.wav"},
    "claude": {"voice": "Star", "script": "speak_code.sh", "voice_ref": "Star_English.wav"},
    "gemini": {"voice": "Hawley", "script": "speak_gemini.sh", "voice_ref": "Hawley_English.wav"},
    "codex": {"voice": "Jadakiss", "script": "speak_codex.sh", "voice_ref": "Jadakiss_English.wav"},
    "esco": {"voice": "Snoop", "script": "speak_companion.sh", "voice_ref": "Snoop_English.wav"},
    "vibe": {"voice": "Busta", "script": "speak_vibe.sh", "voice_ref": "Busta_English.wav"},
    "opencode": {"voice": "OJ", "script": "speak_opencode.sh", "voice_ref": "OJ_English.wav"},
    "ollama": {"voice": "Beatking", "script": "speak_ollama.sh", "voice_ref": "Beatking_English.wav"},
    "teammate-1": {"voice": "Styles P", "script": "speak_teammate1.sh", "voice_ref": "StylesP_English.wav"},
    "teammate-2": {"voice": "Sheek Louch", "script": "speak_teammate2.sh", "voice_ref": "SheekLouch_English.wav"},
    "teammate-3": {"voice": "Raekwon", "script": "speak_teammate3.sh", "voice_ref": "Raekwon_English.wav"},
    "teammate-4": {"voice": "Ghostface", "script": "speak_teammate4.sh", "voice_ref": "Ghostface_English.wav"},
}

# Subprocess mode voice references — used for direct VOXXXTEND tts_worker spawning
SUBPROCESS_VOICE_DIR = VOXXXTEND_ROOT / "voices" / "refs"


def resolve_voice(agent_or_voice: str) -> str | None:
    """Resolve an agent name to a VOXXXTEND script path.

    Accepts either an agent name (e.g., 'qwen') or a direct voice
    script name (e.g., 'speak_qwen.sh'). Returns the full path to
    the script, or None if not found.
    """
    # Try as agent name first
    if agent_or_voice in VOICE_MAP:
        script_name = VOICE_MAP[agent_or_voice]["script"]
        script_path = VOXXXTEND_ROOT / "bin" / script_name
        if script_path.exists():
            return str(script_path)
        return None

    # Try as direct script name
    if agent_or_voice.endswith(".sh"):
        script_path = VOXXXTEND_ROOT / "bin" / agent_or_voice
        if script_path.exists():
            return str(script_path)

    return None


def resolve_voice_subprocess(agent_or_voice: str) -> str:
    """Resolve an agent name to a voice reference file for subprocess mode.

    Returns the path to the voice reference WAV file, or raises ValueError
    if the voice is unknown.
    """
    if agent_or_voice in VOICE_MAP:
        voice_ref = VOICE_MAP[agent_or_voice]["voice_ref"]
        return str(SUBPROCESS_VOICE_DIR / voice_ref)

    # Unknown voice — return empty string to signal failure
    return ""


def dispatch(text: str | None, voice: str | None, **kwargs) -> dict:
    """Dispatch a TTS request to VOXXXTEND.

    Args:
        text: The text to speak.
        voice: Agent name (e.g., 'qwen') or voice script name.
        **kwargs: Additional params (ignored for now, reserved for future).

    Returns:
        dict with 'status', optionally 'voice', 'text', 'error'.
    """
    # Validate inputs
    if not text or not text.strip():
        return {"status": "error", "error": "Text is empty or None"}

    if not voice:
        return {"status": "error", "error": "Voice is None — specify an agent name"}

    # Resolve voice
    script_path = resolve_voice(voice)
    if script_path is None:
        known = ", ".join(sorted(VOICE_MAP.keys()))
        return {
            "status": "error",
            "error": f"Voice script not found for '{voice}'. Known agents: {known}",
        }

    # Get voice display name
    voice_name = VOICE_MAP.get(voice, {}).get("voice", voice)

    # Dispatch to VOXXXTEND speak script
    try:
        result = subprocess.run(
            [script_path, text.strip()[:500]],  # Cap at 500 chars
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "VOXXXTEND_PLAYBACK_BACKEND": "afplay"},
        )
        if result.returncode == 0:
            return {
                "status": "ok",
                "voice": voice_name,
                "text": text.strip()[:100],
                "script": os.path.basename(script_path),
            }
        else:
            stderr = result.stderr.strip()[:200] if result.stderr else "Unknown error"
            return {
                "status": "error",
                "error": f"VOXXXTEND script failed: {stderr}",
                "voice": voice_name,
            }
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "error": f"TTS timed out after 30s for voice '{voice_name}'",
        }
    except FileNotFoundError:
        return {
            "status": "error",
            "error": f"Script not found: {script_path}",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
        }


def dispatch_subprocess(text: str | None, voice: str | None, **kwargs) -> dict:
    """Dispatch TTS via subprocess — fresh process per generation.

    Spawns VOXXXTEND's tts_worker.py as a subprocess to generate audio.
    This avoids the MLX KV cache corruption that causes silence on
    long text in persistent processes.

    Args:
        text: The text to speak.
        voice: Agent name (e.g., 'qwen').
        **kwargs: Reserved for future params.

    Returns:
        dict with 'status', optionally 'voice', 'text', 'error'.
    """
    # Validate inputs
    if not text or not text.strip():
        return {"status": "error", "error": "Text is empty or None"}

    if not voice:
        return {"status": "error", "error": "Voice is None — specify an agent name"}

    if voice not in VOICE_MAP:
        known = ", ".join(sorted(VOICE_MAP.keys()))
        return {
            "status": "error",
            "error": f"Unknown voice '{voice}'. Known agents: {known}",
        }

    # Truncate long text to prevent issues
    max_chars = 1000
    text = text.strip()[:max_chars]

    # Resolve voice reference path
    voice_ref = resolve_voice_subprocess(voice)
    if not voice_ref:
        return {
            "status": "error",
            "error": f"Voice reference not found for '{voice}'",
        }

    voice_name = VOICE_MAP[voice]["voice"]

    # Build request for VOXXXTEND tts_worker
    request = json.dumps({
        "text": text,
        "voice_ref": voice_ref,
        "temperature": kwargs.get("temperature", 0.15),
        "top_p": kwargs.get("top_p", 0.6),
        "top_k": kwargs.get("top_k", 150),
    })

    # Spawn VOXXXTEND tts_worker as subprocess
    vx_tts_worker = VOXXXTEND_ROOT / "bin" / "tts_worker.py"
    try:
        result = subprocess.run(
            [sys.executable, str(vx_tts_worker)],
            input=request.encode("utf-8"),
            capture_output=True,
            timeout=60,
            env={**os.environ, "TQDM_DISABLE": "1"},
        )
        if result.returncode == 0:
            return {
                "status": "ok",
                "voice": voice_name,
                "text": text[:100],
                "mode": "subprocess",
                "script": "tts_worker.py",
            }
        else:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()[:200]
            return {
                "status": "error",
                "error": stderr or f"VOXXXTEND tts_worker exited {result.returncode}",
                "voice": voice_name,
                "mode": "subprocess",
            }
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "error": f"TTS subprocess timed out after 60s for voice '{voice_name}'",
        }
    except FileNotFoundError:
        return {
            "status": "error",
            "error": f"VOXXXTEND tts_worker not found at {vx_tts_worker}",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
        }


def main():
    """CLI entry point — read JSON from stdin, dispatch, write JSON to stdout."""
    try:
        input_data = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        if not input_data:
            json.dump({"status": "error", "error": "Empty stdin"}, sys.stdout)
            sys.exit(1)

        request = json.loads(input_data)
        text = request.get("text")
        voice = request.get("voice")

        result = dispatch(text=text, voice=voice)
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
        sys.exit(0 if result["status"] == "ok" else 1)

    except json.JSONDecodeError as e:
        json.dump({"status": "error", "error": f"Invalid JSON: {e}"}, sys.stdout)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        json.dump({"status": "error", "error": str(e)}, sys.stdout)
        sys.exit(1)


if __name__ == "__main__":
    main()
