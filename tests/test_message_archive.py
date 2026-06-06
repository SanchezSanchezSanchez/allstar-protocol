#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Message Archive Test Suite

Tests message archiving (B1), /api/chat merge (B2), and
archive failure non-fatality.

NOTE: These tests exercise behavior that requires Bellucci's changes:
  - lib/message_archive.py (B1)
  - lib/message_bus.py archive integration (B1)
  - lib/dashboard_server.py _handle_chat() merge (B2)

Run: python3 -m unittest tests/test_message_archive.py -v
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch, MagicMock

# Project root and lib path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = PROJECT_ROOT / "lib"
sys.path.insert(0, str(LIB_DIR))

import message_bus
from message_bus import send_message, _atomic_write_json, PROTOCOL_ROOT


class TestMessageArchive(unittest.TestCase):
    """Tests for message_archive.py + message_bus.py integration (B1)."""

    def setUp(self):
        """Create isolated inbox, sent, and outbox directories in tmp."""
        self.tmpdir = Path(tempfile.mkdtemp(prefix="allstar_archive_test_"))
        self.inbox_dir = self.tmpdir / "inbox"
        self.sent_dir = self.tmpdir / "sent"
        self.inbox_dir.mkdir()
        self.sent_dir.mkdir()

        # Patch INBOX_DIR and OUTBOX_DIR in message_bus
        self.inbox_patcher = patch.object(message_bus, "INBOX_DIR", self.inbox_dir)
        self.inbox_patcher.start()

        # Patch activity logging to avoid real log writes
        self.log_patcher = patch("message_bus.log_activity").start()

        self.addCleanup(patch.stopall)

    def tearDown(self):
        shutil.rmtree(str(self.tmpdir), ignore_errors=True)

    def _get_archive_module(self):
        """Try to import message_archive (may not exist until Bellucci creates it)."""
        try:
            import message_archive
            return message_archive
        except ImportError:
            return None

    def test_sent_message_archived_in_sent_dir(self):
        """send_message() creates a copy in sent/{from_agent}/ directory."""
        archive = self._get_archive_module()
        if archive is None:
            self.skipTest("message_archive.py not yet created (waiting for Bellucci B1)")

        # Patch sent dir in archive module
        with patch.object(archive, "SENT_DIR", self.sent_dir):
            send_message(
                from_agent="claude-lead",
                to_agent="gemini",
                msg_type="task",
                subject="Test task",
                body="Do this work",
            )

        sent_agent_dir = self.sent_dir / "claude-lead"
        self.assertTrue(sent_agent_dir.exists(), "sent/claude-lead/ directory should be created")

        sent_files = list(sent_agent_dir.glob("*.json"))
        self.assertGreater(len(sent_files), 0, "No sent message files found")

        msg = json.loads(sent_files[0].read_text())
        self.assertEqual(msg.get("from"), "claude-lead")
        self.assertEqual(msg.get("to"), "gemini")
        self.assertEqual(msg.get("subject"), "Test task")

    def test_archive_called_by_send_message(self):
        """send_message() calls archive_sent() after inbox write."""
        archive = self._get_archive_module()
        if archive is None:
            self.skipTest("message_archive.py not yet created (waiting for Bellucci B1)")

        with patch.object(archive, "SENT_DIR", self.sent_dir):
            with patch.object(archive, "archive_sent", wraps=archive.archive_sent) as mock_archive:
                send_message(
                    from_agent="teammate-1",
                    to_agent="claude-lead",
                    msg_type="status",
                    subject="Done",
                    body="Workstream A complete",
                )
                mock_archive.assert_called_once()

    def test_archive_failure_non_fatal(self):
        """Archive error does NOT break message delivery to inbox.

        If message_archive.py is broken/missing, inbox write still completes.
        """
        # Simulate archive_sent raising an exception
        def bad_archive(msg):
            raise OSError("Disk full")

        archive = self._get_archive_module()

        if archive is not None:
            # If the module exists, patch archive_sent to fail
            with patch.object(archive, "archive_sent", side_effect=bad_archive):
                # send_message should still succeed
                result = send_message(
                    from_agent="claude-lead",
                    to_agent="gemini",
                    msg_type="task",
                    subject="Resilience test",
                    body="This must still deliver",
                )
                # Inbox file should exist
                self.assertIsNotNone(result)
                self.assertTrue(Path(result).exists(), "Inbox message must exist even if archive fails")
        else:
            # message_archive.py doesn't exist yet — verify send_message works anyway
            # (the try/except in message_bus.py handles ImportError)
            result = send_message(
                from_agent="claude-lead",
                to_agent="gemini",
                msg_type="task",
                subject="No archive test",
                body="Delivers without archive",
            )
            self.assertIsNotNone(result)
            self.assertTrue(Path(result).exists())

    def test_inbox_delivery_independent_of_archive(self):
        """Inbox file always created even when archive is unavailable."""
        # This test works regardless of whether message_archive.py exists
        result_path = send_message(
            from_agent="gemini",
            to_agent="claude-lead",
            msg_type="result",
            subject="Work complete",
            body="All tasks done",
        )
        self.assertTrue(Path(result_path).exists(), "Inbox message must always be created")
        msg = json.loads(Path(result_path).read_text())
        self.assertEqual(msg["from"], "gemini")
        self.assertEqual(msg["to"], "claude-lead")


class TestArchiveDirectly(unittest.TestCase):
    """Direct tests for message_archive.archive_sent() (B1)."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="allstar_archive_direct_"))

    def tearDown(self):
        shutil.rmtree(str(self.tmpdir), ignore_errors=True)

    def _get_archive_module(self):
        try:
            import message_archive
            return message_archive
        except ImportError:
            return None

    def test_archive_sent_creates_file(self):
        """archive_sent() creates a JSON file in sent/{from}/ directory."""
        archive = self._get_archive_module()
        if archive is None:
            self.skipTest("message_archive.py not yet created (waiting for Bellucci B1)")

        msg = {
            "from": "test-agent",
            "to": "other-agent",
            "type": "task",
            "subject": "Test",
            "body": "Test body",
            "timestamp": "2026-03-16T00:00:00Z",
        }

        with patch.object(archive, "SENT_DIR", self.tmpdir / "sent"):
            dest = archive.archive_sent(msg)

        self.assertTrue(dest.exists(), "Archive file should be created")
        stored = json.loads(dest.read_text())
        self.assertEqual(stored["from"], "test-agent")

    def test_archive_sent_uses_atomic_write(self):
        """archive_sent() uses atomic write (no partial file visible)."""
        archive = self._get_archive_module()
        if archive is None:
            self.skipTest("message_archive.py not yet created")

        msg = {
            "from": "a", "to": "b", "type": "task",
            "subject": "x", "body": "y", "timestamp": "2026-01-01T00:00:00Z",
        }

        with patch.object(archive, "SENT_DIR", self.tmpdir / "sent"):
            dest = archive.archive_sent(msg)

        # No .tmp files should remain
        tmp_files = list(dest.parent.glob("*.tmp"))
        self.assertEqual(len(tmp_files), 0, "Temp files should not remain after atomic write")


class TestChatEndpointMerge(unittest.TestCase):
    """Tests for /api/chat returning both sent + received messages (B2).

    These tests start a real dashboard server on a free port to verify
    the merged response. Skipped if dashboard_server fails to import
    (e.g., before Bellucci's changes are merged).
    """

    @classmethod
    def setUpClass(cls):
        try:
            import dashboard_server
            cls.dashboard_server = dashboard_server
            cls.available = True
        except ImportError as e:
            cls.available = False
            cls.import_error = str(e)

    def setUp(self):
        if not self.available:
            self.skipTest(f"dashboard_server not importable: {self.import_error if not self.available else ''}")

        self.tmpdir = Path(tempfile.mkdtemp(prefix="allstar_chat_test_"))
        self.inbox_dir = self.tmpdir / "inbox"
        self.sent_dir = self.tmpdir / "sent"
        self.inbox_dir.mkdir()
        self.sent_dir.mkdir()

    def tearDown(self):
        shutil.rmtree(str(self.tmpdir), ignore_errors=True)

    def _write_msg(self, directory, agent, msg_dict):
        """Write a message JSON file into directory/agent/."""
        agent_dir = directory / agent
        agent_dir.mkdir(exist_ok=True)
        filename = f"20260316T000001Z_test.json"
        path = agent_dir / filename
        _atomic_write_json(path, msg_dict)
        return path

    def test_chat_handler_merges_sent_and_received(self):
        """_handle_chat() merges inbox/ and sent/ messages.

        Requires Bellucci's B2 change to dashboard_server.py — will fail
        until _handle_chat reads from both inbox/ and sent/ directories.
        """
        import inspect
        src = inspect.getsource(self.dashboard_server.DashboardHandler._handle_chat)
        if '"sent"' not in src and "sent/" not in src and "sent_dir" not in src:
            self.skipTest("Waiting for Bellucci B2: _handle_chat doesn't merge sent/ yet")
        # Write a received message
        received_msg = {
            "from": "gemini", "to": "claude-lead",
            "type": "status", "subject": "Done", "body": "Task complete",
            "timestamp": "2026-03-16T00:00:01Z",
        }
        self._write_msg(self.inbox_dir, "claude-lead", received_msg)

        # Write a sent message
        sent_msg = {
            "from": "claude-lead", "to": "gemini",
            "type": "task", "subject": "Do this", "body": "Task body",
            "timestamp": "2026-03-16T00:00:02Z",
        }
        self._write_msg(self.sent_dir, "claude-lead", sent_msg)

        # Test _handle_chat() directly by patching PROTOCOL_ROOT
        with patch.object(self.dashboard_server, "PROTOCOL_ROOT", self.tmpdir):
            handler = MagicMock()
            handler._send_json = MagicMock()
            # Call _handle_chat as unbound method
            self.dashboard_server.DashboardHandler._handle_chat(handler)

        call_args = handler._send_json.call_args
        self.assertIsNotNone(call_args, "_send_json should have been called")
        response = call_args[0][0]

        messages = response.get("messages", [])
        self.assertGreaterEqual(len(messages), 2, "Should have both sent and received messages")

        directions = {m.get("_direction") for m in messages}
        self.assertIn("sent", directions, "Sent messages should be tagged with _direction=sent")
        self.assertIn("received", directions, "Received messages should be tagged with _direction=received")

    def test_chat_handler_graceful_when_sent_missing(self):
        """_handle_chat() works even if sent/ directory doesn't exist yet."""
        # Only inbox exists, no sent/
        shutil.rmtree(str(self.sent_dir))

        received_msg = {
            "from": "qwen", "to": "claude-lead",
            "type": "status", "subject": "Hi", "body": "Ready",
            "timestamp": "2026-03-16T00:00:00Z",
        }
        self._write_msg(self.inbox_dir, "claude-lead", received_msg)

        with patch.object(self.dashboard_server, "PROTOCOL_ROOT", self.tmpdir):
            handler = MagicMock()
            handler._send_json = MagicMock()
            # Should not crash when sent/ doesn't exist
            try:
                self.dashboard_server.DashboardHandler._handle_chat(handler)
            except Exception as e:
                self.fail(f"_handle_chat crashed when sent/ missing: {e}")

        response = handler._send_json.call_args[0][0]
        self.assertIn("messages", response)


if __name__ == "__main__":
    unittest.main(verbosity=2)
