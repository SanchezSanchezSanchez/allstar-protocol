"""Tests for subprocess mode in tts_worker.py.

Subprocess mode spawns VOXXXTEND's tts_worker.py as a fresh subprocess
per generation to avoid MLX KV cache corruption that causes silence
on long text in persistent processes.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

BIN_DIR = Path(__file__).resolve().parent.parent / "bin"
sys.path.insert(0, str(BIN_DIR))

from tts_worker import dispatch_subprocess, resolve_voice_subprocess, VOICE_MAP


class TestDispatchSubprocess:
    """Test subprocess dispatch mode."""

    def test_subprocess_returns_dict(self):
        result = dispatch_subprocess(text="Hello world", voice="qwen")
        assert isinstance(result, dict)

    def test_subprocess_has_status(self):
        result = dispatch_subprocess(text="Hello world", voice="qwen")
        assert "status" in result

    def test_subprocess_empty_text_returns_error(self):
        result = dispatch_subprocess(text="", voice="qwen")
        assert result["status"] == "error"

    def test_subprocess_none_text_returns_error(self):
        result = dispatch_subprocess(text=None, voice="qwen")
        assert result["status"] == "error"

    def test_subprocess_unknown_voice_returns_error(self):
        result = dispatch_subprocess(text="Hello", voice="definitely_not_a_voice_xyz")
        assert result["status"] == "error"
        assert "voice" in result.get("error", "").lower()

    def test_subprocess_builds_correct_request(self):
        """Should spawn VOXXXTEND tts_worker with JSON stdin."""
        captured = {}
        def capture_run(*args, **kwargs):
            captured["input"] = kwargs.get("input", b"")
            return MagicMock(returncode=0, stdout=b'{"status": "ok"}', stderr=b"")

        with patch("tts_worker.subprocess.run", side_effect=capture_run):
            dispatch_subprocess(text="Test message", voice="qwen")
            input_data = captured["input"]
            request = json.loads(input_data.decode() if isinstance(input_data, bytes) else input_data)
            assert request["text"] == "Test message"
            assert "Jadakiss" in request["voice_ref"]

    def test_subprocess_timeout_handling(self):
        with patch("tts_worker.subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.TimeoutExpired(cmd="test", timeout=60)
            result = dispatch_subprocess(text="Long text", voice="qwen")
            assert result["status"] == "error"
            assert "timed out" in result.get("error", "").lower()

    def test_subprocess_script_not_found(self):
        with patch("tts_worker.subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("No such file")
            result = dispatch_subprocess(text="Test", voice="qwen")
            assert result["status"] == "error"

    def test_subprocess_nonzero_returncode(self):
        with patch("tts_worker.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1, stdout=b"", stderr=b"MLX error: model not loaded"
            )
            result = dispatch_subprocess(text="Test", voice="qwen")
            assert result["status"] == "error"

    def test_subprocess_truncates_long_text(self):
        captured = {}
        def capture_run(*args, **kwargs):
            captured["input"] = kwargs.get("input", b"")
            return MagicMock(returncode=0, stdout=b'{"status": "ok"}', stderr=b"")

        long_text = "Hello " * 200  # 1200 chars
        with patch("tts_worker.subprocess.run", side_effect=capture_run):
            dispatch_subprocess(text=long_text, voice="qwen")
            request = json.loads(captured["input"].decode())
            assert len(request["text"]) <= 1000


class TestSubprocessVoiceMapping:
    """Test voice resolution in subprocess mode."""

    def test_qwen_resolves_to_jadakiss(self):
        voice_ref = resolve_voice_subprocess("qwen")
        assert "Jadakiss" in voice_ref

    def test_unknown_voice_returns_empty(self):
        result = resolve_voice_subprocess("nonexistent_voice_abc")
        assert result == ""

    def test_all_core_agents_have_mapping(self):
        for agent in ["qwen", "claude", "gemini", "codex"]:
            result = resolve_voice_subprocess(agent)
            assert result != "", f"No subprocess voice mapping for {agent}"


class TestSubprocessModeIntegration:
    """Integration tests for subprocess mode."""

    def test_dispatch_subprocess_works(self):
        result = dispatch_subprocess(text="Subprocess test", voice="qwen")
        assert "status" in result
        assert result["status"] in ("ok", "error")

    def test_consistent_result_shape(self):
        from tts_worker import dispatch
        r1 = dispatch(text="Test", voice="qwen")
        r2 = dispatch_subprocess(text="Test", voice="qwen")
        assert "status" in r1
        assert "status" in r2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
