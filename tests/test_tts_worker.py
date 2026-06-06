"""Tests for bin/tts_worker.py — TTS worker that dispatches to VOXXXTEND.

The tts_worker is a subprocess wrapper that:
  1. Accepts text + voice params via JSON
  2. Dispatches to VOXXXTEND's vx_speak or speak scripts
  3. Returns audio path or error status
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

BIN_DIR = Path(__file__).resolve().parent.parent / "bin"
sys.path.insert(0, str(BIN_DIR))


def _worker_path():
    return BIN_DIR / "tts_worker.py"


class TestTTSWorkerCLI:
    """Test tts_worker.py as a CLI tool."""

    def test_worker_file_exists(self):
        """bin/tts_worker.py must exist."""
        assert _worker_path().exists(), f"tts_worker.py not found at {_worker_path()}"

    def test_worker_is_executable(self):
        """bin/tts_worker.py must be executable."""
        assert os.access(_worker_path(), os.X_OK), "tts_worker.py is not executable"

    def test_worker_has_shebang(self):
        """bin/tts_worker.py must have proper shebang line."""
        content = _worker_path().read_text()
        assert content.startswith("#!/usr/bin/env python3"), "Missing or incorrect shebang"

    def test_worker_has_docstring(self):
        """bin/tts_worker.py must have a module docstring."""
        content = _worker_path().read_text()
        assert '"""' in content, "Missing module docstring"


class TestTTSWorkerModule:
    """Test tts_worker module imports and functions."""

    def test_import_worker_module(self):
        """tts_worker module must be importable."""
        import tts_worker
        assert tts_worker is not None

    def test_worker_has_dispatch_function(self):
        """tts_worker must expose a dispatch() function."""
        from tts_worker import dispatch
        assert callable(dispatch)

    def test_dispatch_returns_dict(self):
        """dispatch() must return a dict with status/result/error keys."""
        from tts_worker import dispatch
        result = dispatch(text="Hello world", voice="Jadakiss")
        assert isinstance(result, dict), f"Expected dict, got {type(result)}"
        assert "status" in result, "Result missing 'status' key"
        assert result["status"] in ("ok", "error"), f"Invalid status: {result['status']}"


class TestTTSWorkerDispatch:
    """Test the dispatch function with various inputs."""

    def test_dispatch_empty_text(self):
        """dispatch() with empty text should return error."""
        from tts_worker import dispatch
        result = dispatch(text="", voice="Jadakiss")
        assert result["status"] == "error"
        assert "text" in result.get("error", "").lower() or "empty" in result.get("error", "").lower()

    def test_dispatch_none_text(self):
        """dispatch() with None text should return error."""
        from tts_worker import dispatch
        result = dispatch(text=None, voice="Jadakiss")
        assert result["status"] == "error"

    def test_dispatch_no_voice(self):
        """dispatch() without voice should return error."""
        from tts_worker import dispatch
        result = dispatch(text="Hello", voice=None)
        assert result["status"] == "error"
        assert "voice" in result.get("error", "").lower()

    def test_dispatch_unknown_voice(self):
        """dispatch() with unknown voice should return error."""
        from tts_worker import dispatch
        result = dispatch(text="Hello", voice="nonexistent_voice_xyz")
        assert result["status"] == "error"
        assert "voice" in result.get("error", "").lower()

    def test_dispatch_known_voice_mapping(self):
        """dispatch() should map agent names to voice identities."""
        from tts_worker import dispatch
        # Qwen/Jadakiss should be a known mapping
        result = dispatch(text="Test message", voice="qwen")
        assert result["status"] == "ok" or result["status"] == "error"  # Either is fine if voice script missing
        # If status is error, it should be about missing script, not unknown voice
        if result["status"] == "error":
            assert "script" in result.get("error", "").lower() or "not found" in result.get("error", "").lower()


class TestTTSWorkerConfig:
    """Test configuration and voice mapping."""

    def test_voice_map_exists(self):
        """tts_worker must expose VOICE_MAP."""
        from tts_worker import VOICE_MAP
        assert isinstance(VOICE_MAP, dict)
        assert len(VOICE_MAP) > 0

    def test_voice_map_has_qwen(self):
        """VOICE_MAP must include qwen -> Jadakiss mapping."""
        from tts_worker import VOICE_MAP
        assert "qwen" in VOICE_MAP

    def test_voice_map_has_common_agents(self):
        """VOICE_MAP must include all core team agents."""
        from tts_worker import VOICE_MAP
        required = {"qwen", "claude", "gemini", "codex"}
        for agent in required:
            assert agent in VOICE_MAP, f"Missing voice mapping for {agent}"

    def test_resolve_voice_path(self):
        """resolve_voice() should return path for known voices."""
        from tts_worker import resolve_voice
        path = resolve_voice("qwen")
        assert path is not None
        assert isinstance(path, str)


class TestTTSWorkerSubprocess:
    """Test subprocess dispatch mode."""

    def test_subprocess_dispatch(self):
        """Worker should be callable as subprocess with JSON input."""
        worker = _worker_path()
        request = json.dumps({"text": "Hello", "voice": "qwen"})
        result = subprocess.run(
            [sys.executable, str(worker)],
            input=request,
            capture_output=True,
            text=True,
            timeout=30,
        )
        # Should produce valid JSON output
        output = result.stdout.strip()
        if output:
            parsed = json.loads(output)
            assert "status" in parsed


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
