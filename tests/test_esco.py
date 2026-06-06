#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — ESCO Bridge Test Suite

Tests esco_bridge.py: transcription forwarding, duplicate detection,
and state persistence across dashboard restarts.

Run: python3 -m unittest tests/test_esco.py -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Project root and lib path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = PROJECT_ROOT / "lib"
sys.path.insert(0, str(LIB_DIR))

import esco_bridge


class TestEscoBridgeForwarding(unittest.TestCase):
    """Tests for check_and_forward() — transcription forwarding and deduplication."""

    def setUp(self):
        """Use a temp state file and mock HTTP + message_bus for isolation."""
        self.tmpdir = tempfile.mkdtemp(prefix="allstar_esco_test_")
        self.state_file = Path(self.tmpdir) / ".esco_bridge_state"

        # Patch the module-level STATE_FILE to our temp location
        self.state_patcher = patch.object(esco_bridge, "STATE_FILE", self.state_file)
        self.state_patcher.start()

        # Patch send_message to capture calls without touching real inbox
        self.send_mock = patch.object(esco_bridge, "send_message").start()
        # Patch log_activity to avoid touching real log
        self.log_mock = patch.object(esco_bridge, "log_activity").start()

        self.addCleanup(patch.stopall)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _mock_stt_response(self, total, transcriptions):
        """Build a mock urlopen response for the STT endpoint."""
        import io
        response_data = json.dumps({
            "total": total,
            "transcriptions": transcriptions,
        }).encode()

        mock_resp = MagicMock()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.read.return_value = response_data
        return mock_resp

    def test_new_transcription_forwarded(self):
        """New ESCO transcription creates an inbox message to claude-lead."""
        transcriptions = [{"text": "Deploy the new feature now"}]
        mock_resp = self._mock_stt_response(total=1, transcriptions=transcriptions)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            new_total, forwarded = esco_bridge.check_and_forward(last_total=0)

        self.assertEqual(forwarded, 1)
        self.send_mock.assert_called_once()
        call_kwargs = self.send_mock.call_args[1] if self.send_mock.call_args[1] else {}
        call_args = self.send_mock.call_args[0] if self.send_mock.call_args[0] else []
        # Verify it was sent to claude-lead
        all_args = list(call_args) + list(call_kwargs.values())
        self.assertIn("claude-lead", all_args)
        self.assertIn("esco", all_args)

    def test_multiple_new_transcriptions_all_forwarded(self):
        """All new items in delta are forwarded."""
        transcriptions = [
            {"text": "First command"},
            {"text": "Second command"},
            {"text": "Third command"},
        ]
        mock_resp = self._mock_stt_response(total=3, transcriptions=transcriptions)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            new_total, forwarded = esco_bridge.check_and_forward(last_total=0)

        self.assertEqual(forwarded, 3)
        self.assertEqual(self.send_mock.call_count, 3)

    def test_duplicate_total_not_forwarded(self):
        """Same total count (no new transcriptions) does NOT re-forward."""
        transcriptions = [{"text": "Old command"}]
        mock_resp = self._mock_stt_response(total=1, transcriptions=transcriptions)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            # First call: processes 1 item
            new_total, forwarded = esco_bridge.check_and_forward(last_total=0)
        self.assertEqual(forwarded, 1)
        self.send_mock.reset_mock()

        # Second call: same total — nothing new to forward
        with patch("urllib.request.urlopen", return_value=mock_resp):
            new_total2, forwarded2 = esco_bridge.check_and_forward(last_total=new_total)

        self.assertEqual(forwarded2, 0)
        self.send_mock.assert_not_called()

    def test_lower_total_not_forwarded(self):
        """If total is lower than last_total (impossible in practice), nothing forwarded."""
        mock_resp = self._mock_stt_response(total=2, transcriptions=[{"text": "x"}])

        with patch("urllib.request.urlopen", return_value=mock_resp):
            new_total, forwarded = esco_bridge.check_and_forward(last_total=5)

        self.assertEqual(forwarded, 0)
        self.send_mock.assert_not_called()

    def test_empty_transcription_text_skipped(self):
        """Transcription items with empty text are silently skipped."""
        transcriptions = [{"text": ""}, {"text": "   "}, {"text": "Real command"}]
        mock_resp = self._mock_stt_response(total=3, transcriptions=transcriptions)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            new_total, forwarded = esco_bridge.check_and_forward(last_total=0)

        # Only the non-empty one should be forwarded
        self.assertEqual(forwarded, 1)

    def test_stt_endpoint_unreachable_no_crash(self):
        """If VOXXXTEND is not running, check_and_forward returns (last_total, 0) gracefully."""
        import urllib.error

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            new_total, forwarded = esco_bridge.check_and_forward(last_total=3)

        self.assertEqual(forwarded, 0)
        self.assertEqual(new_total, 3)  # Returns unchanged last_total on error
        self.send_mock.assert_not_called()


class TestEscoBridgeStatePersistence(unittest.TestCase):
    """Tests for state file persistence across dashboard restarts."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="allstar_esco_state_test_")
        self.state_file = Path(self.tmpdir) / ".esco_bridge_state"

        self.state_patcher = patch.object(esco_bridge, "STATE_FILE", self.state_file)
        self.state_patcher.start()

        self.send_mock = patch.object(esco_bridge, "send_message").start()
        self.log_mock = patch.object(esco_bridge, "log_activity").start()

        self.addCleanup(patch.stopall)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _mock_stt_response(self, total, transcriptions):
        response_data = json.dumps({
            "total": total,
            "transcriptions": transcriptions,
        }).encode()
        mock_resp = MagicMock()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.read.return_value = response_data
        return mock_resp

    def test_state_file_written_after_forward(self):
        """State file is written after processing transcriptions."""
        mock_resp = self._mock_stt_response(total=5, transcriptions=[
            {"text": "cmd1"}, {"text": "cmd2"}, {"text": "cmd3"},
            {"text": "cmd4"}, {"text": "cmd5"},
        ])

        with patch("urllib.request.urlopen", return_value=mock_resp):
            esco_bridge.check_and_forward(last_total=0)

        self.assertTrue(self.state_file.exists(), "State file should exist after forward")
        state = json.loads(self.state_file.read_text())
        self.assertEqual(state.get("last_total"), 5)

    def test_dashboard_restart_recovery(self):
        """After restart (state file exists), last_total is restored and no re-forward."""
        # Simulate state written by a previous session
        self.state_file.write_text(json.dumps({"last_total": 10}))

        # New dashboard instance: load_state should return 10
        loaded = esco_bridge._load_state()
        self.assertEqual(loaded, 10)

        # With total=10 (no new items), forwarding should be 0
        mock_resp = self._mock_stt_response(
            total=10,
            transcriptions=[{"text": f"old cmd {i}"} for i in range(10)],
        )
        with patch("urllib.request.urlopen", return_value=mock_resp):
            new_total, forwarded = esco_bridge.check_and_forward(last_total=10)

        self.assertEqual(forwarded, 0)
        self.send_mock.assert_not_called()

    def test_corrupted_state_file_falls_back_to_zero(self):
        """Corrupted state file falls back to 0 (safe default)."""
        self.state_file.write_text("NOT VALID JSON {{{")
        loaded = esco_bridge._load_state()
        self.assertEqual(loaded, 0)

    def test_missing_state_file_returns_zero(self):
        """Missing state file returns 0 (fresh start)."""
        self.assertFalse(self.state_file.exists())
        loaded = esco_bridge._load_state()
        self.assertEqual(loaded, 0)

    def test_only_delta_forwarded_after_restart(self):
        """After restart with state=5, only items 6-8 (delta) are forwarded."""
        # Simulate state from previous session
        self.state_file.write_text(json.dumps({"last_total": 5}))
        last_total = esco_bridge._load_state()  # = 5

        # New items 6, 7, 8
        transcriptions = [
            {"text": f"cmd {i}"} for i in range(1, 9)  # 8 items
        ]
        mock_resp = self._mock_stt_response(total=8, transcriptions=transcriptions)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            new_total, forwarded = esco_bridge.check_and_forward(last_total=last_total)

        # Delta = 8 - 5 = 3 new items
        self.assertEqual(forwarded, 3)
        self.assertEqual(new_total, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
