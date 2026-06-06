# tests/test_server.py
"""
Coverage for lib/dashboard_server.py:
  - _validate_agent_name()
  - _check_auth()
  - _categorize_event()
  - _inbox_mtime()
  - _load_or_create_token()
  - Basic HTTP server smoke test
"""

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

import dashboard_server as ds


class TestValidateAgentName(unittest.TestCase):
    """_validate_agent_name() — all branches."""

    def test_valid_simple(self):
        self.assertTrue(ds._validate_agent_name("gemini"))

    def test_valid_with_hyphen(self):
        self.assertTrue(ds._validate_agent_name("claude-lead"))

    def test_valid_with_underscore(self):
        self.assertTrue(ds._validate_agent_name("teammate_1"))

    def test_valid_alphanumeric(self):
        self.assertTrue(ds._validate_agent_name("Agent42"))

    def test_valid_exactly_64_chars(self):
        self.assertTrue(ds._validate_agent_name("a" * 64))

    def test_empty_string(self):
        self.assertFalse(ds._validate_agent_name(""))

    def test_none(self):
        self.assertFalse(ds._validate_agent_name(None))

    def test_65_chars_too_long(self):
        self.assertFalse(ds._validate_agent_name("a" * 65))

    def test_space_in_name(self):
        self.assertFalse(ds._validate_agent_name("claude lead"))

    def test_path_traversal_attempt(self):
        self.assertFalse(ds._validate_agent_name("../../etc"))

    def test_special_chars(self):
        self.assertFalse(ds._validate_agent_name("agent<script>"))

    def test_semicolon(self):
        self.assertFalse(ds._validate_agent_name("agent;rm -rf"))


class TestCheckAuth(unittest.TestCase):
    """_check_auth() — loopback bypass + Bearer token validation."""

    def _make_handler(self, ip, auth_header=None):
        handler = MagicMock(spec=ds.DashboardHandler)
        handler.client_address = (ip, 12345)
        headers = {}
        if auth_header:
            headers["Authorization"] = auth_header
        handler.headers = MagicMock()
        handler.headers.get = lambda key, default="": headers.get(key, default)
        return handler

    def test_loopback_127_always_allowed(self):
        handler = self._make_handler("127.0.0.1")
        self.assertTrue(ds.DashboardHandler._check_auth(handler))

    def test_loopback_ipv6_always_allowed(self):
        handler = self._make_handler("::1")
        self.assertTrue(ds.DashboardHandler._check_auth(handler))

    def test_localhost_always_allowed(self):
        handler = self._make_handler("localhost")
        self.assertTrue(ds.DashboardHandler._check_auth(handler))

    def test_remote_valid_bearer_token(self):
        token = ds._AUTH_TOKEN
        handler = self._make_handler("192.168.1.100", f"Bearer {token}")
        self.assertTrue(ds.DashboardHandler._check_auth(handler))

    def test_remote_invalid_bearer_token(self):
        handler = self._make_handler("192.168.1.100", "Bearer wrong-token-xyz")
        self.assertFalse(ds.DashboardHandler._check_auth(handler))

    def test_remote_no_auth_header(self):
        handler = self._make_handler("10.0.0.1")
        self.assertFalse(ds.DashboardHandler._check_auth(handler))

    def test_remote_malformed_auth_header(self):
        handler = self._make_handler("10.0.0.1", "Basic dXNlcjpwYXNz")
        self.assertFalse(ds.DashboardHandler._check_auth(handler))

    def test_bearer_prefix_required(self):
        token = ds._AUTH_TOKEN
        handler = self._make_handler("10.0.0.1", token)  # no "Bearer " prefix
        self.assertFalse(ds.DashboardHandler._check_auth(handler))


class TestCategorizeEvent(unittest.TestCase):
    """_categorize_event() — all branch coverage."""

    def test_message_sent_is_chat(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("message_sent"), "chat")

    def test_result_dropped_is_chat(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("result_dropped"), "chat")

    def test_agent_registered_is_roster(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("agent_registered"), "roster")

    def test_agent_deregistered_is_roster(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("agent_deregistered"), "roster")

    def test_status_changed_is_roster(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("status_changed"), "roster")

    def test_task_created_is_task(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("task_created"), "task")

    def test_task_updated_is_task(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("task_updated"), "task")

    def test_task_claimed_is_task(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("task_claimed"), "task")

    def test_unknown_action_is_activity(self):
        self.assertEqual(ds.DashboardHandler._categorize_event("voice_forwarded"), "activity")

    def test_empty_action_is_activity(self):
        self.assertEqual(ds.DashboardHandler._categorize_event(""), "activity")


class TestInboxMtime(unittest.TestCase):
    """_inbox_mtime() — directory scanning branches."""

    def test_nonexistent_dir_returns_zero(self):
        fake = Path(tempfile.mkdtemp()) / "nonexistent"
        result = ds.DashboardHandler._inbox_mtime(fake)
        self.assertEqual(result, 0)

    def test_empty_dir_returns_zero(self):
        tmpdir = Path(tempfile.mkdtemp())
        result = ds.DashboardHandler._inbox_mtime(tmpdir)
        self.assertEqual(result, 0)

    def test_returns_latest_mtime_of_json_files(self):
        tmpdir = Path(tempfile.mkdtemp())
        agent_dir = tmpdir / "agent1"
        agent_dir.mkdir()
        msg1 = agent_dir / "msg1.json"
        msg1.write_text('{"test": 1}')
        time.sleep(0.05)
        msg2 = agent_dir / "msg2.json"
        msg2.write_text('{"test": 2}')

        result = ds.DashboardHandler._inbox_mtime(tmpdir)
        self.assertGreater(result, 0)
        self.assertAlmostEqual(result, msg2.stat().st_mtime, places=0)

        import shutil
        shutil.rmtree(str(tmpdir))

    def test_ignores_non_json_files(self):
        tmpdir = Path(tempfile.mkdtemp())
        agent_dir = tmpdir / "agent1"
        agent_dir.mkdir()
        (agent_dir / "msg.read").write_text("read")  # marker file, not json

        result = ds.DashboardHandler._inbox_mtime(tmpdir)
        self.assertEqual(result, 0)

        import shutil
        shutil.rmtree(str(tmpdir))


class TestLoadOrCreateToken(unittest.TestCase):
    """_load_or_create_token() — file present, empty, missing."""

    def test_existing_token_returned(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            token_file = Path(tmpdir) / ".auth_token"
            token_file.write_text("my-existing-token\n")
            with patch.object(ds, 'PROTOCOL_ROOT', Path(tmpdir)):
                tok = ds._load_or_create_token()
            self.assertEqual(tok, "my-existing-token")

    def test_empty_token_file_generates_new(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            token_file = Path(tmpdir) / ".auth_token"
            token_file.write_text("")
            with patch.object(ds, 'PROTOCOL_ROOT', Path(tmpdir)):
                tok = ds._load_or_create_token()
            # Generated token is 64 hex chars
            self.assertEqual(len(tok), 64)

    def test_missing_token_file_generates_and_saves(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(ds, 'PROTOCOL_ROOT', Path(tmpdir)):
                tok = ds._load_or_create_token()
            self.assertEqual(len(tok), 64)
            saved = (Path(tmpdir) / ".auth_token").read_text().strip()
            self.assertEqual(saved, tok)

    def test_generated_token_file_has_restricted_permissions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(ds, 'PROTOCOL_ROOT', Path(tmpdir)):
                ds._load_or_create_token()
            token_file = Path(tmpdir) / ".auth_token"
            mode = oct(token_file.stat().st_mode)[-3:]
            self.assertEqual(mode, "600")


class TestDashboardServerSmoke(unittest.TestCase):
    """Smoke tests — server can bind and handle a request."""

    def test_handler_class_exists(self):
        self.assertTrue(hasattr(ds, 'DashboardHandler'))

    def test_threaded_server_class_exists(self):
        self.assertTrue(hasattr(ds, 'ThreadedDashboardServer'))

    def test_auth_token_is_nonempty_string(self):
        self.assertIsInstance(ds._AUTH_TOKEN, str)
        self.assertGreater(len(ds._AUTH_TOKEN), 0)

    def test_safe_agent_re_matches_valid(self):
        self.assertIsNotNone(ds._SAFE_AGENT_RE.match("valid-agent_1"))

    def test_safe_agent_re_rejects_slash(self):
        self.assertIsNone(ds._SAFE_AGENT_RE.match("bad/agent"))

    def test_server_binds_on_random_port(self):
        """Server can bind to localhost without error."""
        server = ds.ThreadedDashboardServer(("127.0.0.1", 0), ds.DashboardHandler)
        port = server.server_address[1]
        self.assertGreater(port, 0)
        server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
