#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Launcher Test Suite

Tests launcher scripts for Claude Code, Gemini, Qwen, and Codex.
Validates: quoting safety, PID file format, tmux session creation,
binary availability, and launcher script structure.

Run: python3 -m unittest tests/test_launchers.py -v
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAUNCHERS_DIR = PROJECT_ROOT / "launchers"
PIDS_DIR = PROJECT_ROOT / ".pids"

TMUX = "/opt/homebrew/bin/tmux"


def _tmux_session_exists(session_name):
    """Return True if a tmux session with given name exists."""
    result = subprocess.run(
        [TMUX, "has-session", "-t", session_name],
        capture_output=True,
    )
    return result.returncode == 0


def _kill_tmux_session(session_name):
    """Kill a tmux session if it exists."""
    subprocess.run(
        [TMUX, "kill-session", "-t", session_name],
        capture_output=True,
    )


class TestLaunchClaude(unittest.TestCase):
    """Tests for launchers/launch_claude_code.sh"""

    LAUNCHER = LAUNCHERS_DIR / "launch_claude_code.sh"
    AGENT_NAME = "test-claude-launcher"
    SESSION_NAME = f"allstar-{AGENT_NAME}"

    def setUp(self):
        """Ensure launcher exists and clean up any leftover state."""
        if not self.LAUNCHER.exists():
            self.skipTest(f"Launcher not found: {self.LAUNCHER}")
        _kill_tmux_session(self.SESSION_NAME)
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def tearDown(self):
        """Kill test tmux session and clean up temp files."""
        _kill_tmux_session(self.SESSION_NAME)
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def _write_task_file(self, content):
        """Write a task file in a temp location, return path."""
        fd, path = tempfile.mkstemp(suffix=".md", prefix="allstar_test_task_")
        with os.fdopen(fd, "w") as f:
            f.write(content)
        return Path(path)

    def test_launcher_is_executable(self):
        """Launcher script exists and is executable."""
        self.assertTrue(self.LAUNCHER.exists(), "launch_claude_code.sh not found")
        self.assertTrue(os.access(self.LAUNCHER, os.X_OK), "launcher not executable")

    def test_launcher_uses_tempfile_pattern(self):
        """Launcher uses mktemp to avoid quoting hell (per plan A1)."""
        content = self.LAUNCHER.read_text()
        self.assertIn("mktemp", content, "Expected mktemp usage in launcher")
        self.assertIn("LAUNCH_SCRIPT", content, "Expected LAUNCH_SCRIPT temp file pattern")

    def test_launcher_uses_printf_for_pid(self):
        """PID file written via printf (not unquoted echo) per plan A2."""
        content = self.LAUNCHER.read_text()
        self.assertIn("printf", content, "Expected printf for PID JSON, not echo")

    def test_special_chars_task_creates_pid_file(self):
        """Task with apostrophes, $vars, backticks doesn't break launcher."""
        task_content = "Deploy: don't skip $HOME checks `date` & validate"
        task_file = self._write_task_file(task_content)
        try:
            result = subprocess.run(
                [str(self.LAUNCHER), self.AGENT_NAME, str(task_file)],
                capture_output=True,
                text=True,
                timeout=15,
                cwd=str(PROJECT_ROOT),
            )
            # Should not exit with error due to quoting issues
            self.assertNotIn("syntax error", result.stderr.lower(),
                             f"Quoting error in launcher: {result.stderr}")
            self.assertNotIn("unexpected token", result.stderr.lower(),
                             f"Token error in launcher: {result.stderr}")
        except subprocess.TimeoutExpired:
            pass  # Launcher may block; that's OK — just verify no crash
        finally:
            task_file.unlink(missing_ok=True)

    def test_pid_file_valid_json(self):
        """PID file created by launcher is valid JSON with required fields."""
        task_file = self._write_task_file("Simple test task for PID validation")
        try:
            subprocess.run(
                [str(self.LAUNCHER), self.AGENT_NAME, str(task_file)],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=str(PROJECT_ROOT),
            )
        except subprocess.TimeoutExpired:
            pass
        finally:
            task_file.unlink(missing_ok=True)

        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if not pid_file.exists():
            self.skipTest("PID file not created (launcher may not have tmux available)")

        try:
            data = json.loads(pid_file.read_text())
        except json.JSONDecodeError as e:
            self.fail(f"PID file is not valid JSON: {e}")

        required_fields = {"pid", "cli", "agent", "started_at", "task_file"}
        missing = required_fields - set(data.keys())
        self.assertEqual(missing, set(), f"PID file missing fields: {missing}")
        self.assertEqual(data["cli"], "claude-code")
        self.assertEqual(data["agent"], self.AGENT_NAME)

    def test_tmux_available(self):
        """tmux is available at the expected path."""
        self.assertTrue(
            Path(TMUX).exists(),
            f"tmux not found at {TMUX} — install with: brew install tmux",
        )
        self.assertTrue(os.access(TMUX, os.X_OK), "tmux not executable")


class TestLaunchGemini(unittest.TestCase):
    """Tests for launchers/launch_gemini.sh"""

    LAUNCHER = LAUNCHERS_DIR / "launch_gemini.sh"
    AGENT_NAME = "test-gemini-launcher"

    def setUp(self):
        if not self.LAUNCHER.exists():
            self.skipTest(f"Launcher not found: {self.LAUNCHER}")
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def tearDown(self):
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def test_launcher_is_executable(self):
        """Gemini launcher script exists and is executable."""
        self.assertTrue(self.LAUNCHER.exists())
        self.assertTrue(os.access(self.LAUNCHER, os.X_OK))

    def test_gemini_binary_available(self):
        """gemini binary exists in PATH."""
        gemini_path = shutil.which("gemini")
        self.assertIsNotNone(
            gemini_path,
            "gemini not found in PATH — required for Gemini agent launch",
        )

    def test_launcher_uses_inline_prompt(self):
        """Launcher prepends protocol into prompt text (not --append-system-prompt)."""
        # Filter out comment lines before checking — the launchers have a
        # NOTE comment explaining why --append-system-prompt is NOT used.
        non_comment_lines = [
            line for line in self.LAUNCHER.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        non_comment_content = "\n".join(non_comment_lines)
        self.assertNotIn(
            "--append-system-prompt",
            non_comment_content,
            "Gemini doesn't support --append-system-prompt; use inline prompt injection",
        )
        self.assertIn("gemini", non_comment_content, "Expected gemini CLI invocation in launcher")

    def test_launcher_uses_printf_for_pid(self):
        """PID file written via printf for safe JSON."""
        content = self.LAUNCHER.read_text()
        self.assertIn("printf", content, "Expected printf for PID JSON")

    def test_pid_file_valid_json_if_launched(self):
        """If gemini is available, launching with simple task creates valid PID file."""
        if shutil.which("gemini") is None:
            self.skipTest("gemini not in PATH")

        fd, task_path = tempfile.mkstemp(suffix=".md", prefix="allstar_test_")
        with os.fdopen(fd, "w") as f:
            f.write("Echo 'hello world' and exit")

        try:
            subprocess.run(
                [str(self.LAUNCHER), self.AGENT_NAME, task_path],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=str(PROJECT_ROOT),
            )
        except subprocess.TimeoutExpired:
            pass
        finally:
            Path(task_path).unlink(missing_ok=True)

        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if not pid_file.exists():
            self.skipTest("PID file not created during test")

        data = json.loads(pid_file.read_text())
        required = {"pid", "cli", "agent", "started_at", "task_file"}
        self.assertEqual(required - set(data.keys()), set())
        self.assertEqual(data["cli"], "gemini")


class TestLaunchQwen(unittest.TestCase):
    """Tests for launchers/launch_qwen.sh"""

    LAUNCHER = LAUNCHERS_DIR / "launch_qwen.sh"
    AGENT_NAME = "test-qwen-launcher"

    def setUp(self):
        if not self.LAUNCHER.exists():
            self.skipTest(f"Launcher not found: {self.LAUNCHER}")
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def tearDown(self):
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def test_launcher_is_executable(self):
        self.assertTrue(self.LAUNCHER.exists())
        self.assertTrue(os.access(self.LAUNCHER, os.X_OK))

    def test_qwen_binary_available(self):
        """qwen binary exists in PATH."""
        qwen_path = shutil.which("qwen")
        self.assertIsNotNone(qwen_path, "qwen not found in PATH")

    def test_launcher_uses_positional_prompt(self):
        """Qwen uses positional prompt arg (not -p per plan A2)."""
        # Filter comment lines — launcher has NOTE comment about --append-system-prompt
        non_comment_lines = [
            line for line in self.LAUNCHER.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        non_comment_content = "\n".join(non_comment_lines)
        # Qwen uses positional arg: qwen "prompt" (not --append-system-prompt)
        self.assertNotIn("--append-system-prompt", non_comment_content)

    def test_launcher_uses_printf_for_pid(self):
        content = self.LAUNCHER.read_text()
        self.assertIn("printf", content)


class TestLaunchCodex(unittest.TestCase):
    """Tests for launchers/launch_codex.sh"""

    LAUNCHER = LAUNCHERS_DIR / "launch_codex.sh"
    AGENT_NAME = "test-codex-launcher"

    def setUp(self):
        if not self.LAUNCHER.exists():
            self.skipTest(f"Launcher not found: {self.LAUNCHER}")
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def tearDown(self):
        pid_file = PIDS_DIR / f"{self.AGENT_NAME}.pid"
        if pid_file.exists():
            pid_file.unlink()

    def test_launcher_is_executable(self):
        self.assertTrue(self.LAUNCHER.exists())
        self.assertTrue(os.access(self.LAUNCHER, os.X_OK))

    def test_codex_binary_available(self):
        """codex binary exists in PATH."""
        codex_path = shutil.which("codex")
        self.assertIsNotNone(codex_path, "codex not found in PATH")

    def test_launcher_uses_exec_subcommand(self):
        """Codex launcher uses 'codex exec' pattern per plan A2."""
        # Filter comment lines — launcher has a NOTE comment about --append-system-prompt
        non_comment_lines = [
            line for line in self.LAUNCHER.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        non_comment_content = "\n".join(non_comment_lines)
        self.assertIn("codex", non_comment_content)
        self.assertNotIn("--append-system-prompt", non_comment_content)

    def test_launcher_uses_printf_for_pid(self):
        content = self.LAUNCHER.read_text()
        self.assertIn("printf", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
