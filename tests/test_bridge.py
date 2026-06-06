#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Bridge Hook Test Suite

Tests allstar_bridge_hook.py by simulating hook input JSON directly.
Validates: spawn detection, termination detection, safe defaults for
unknown output, SendMessage mirroring, and TaskCreate mirroring.

Run: python3 -m unittest tests/test_bridge.py -v
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

# Set env var BEFORE importing bridge hook (it exits at module level if not set)
os.environ["VOXXXTEND_ALLSTAR_ENABLED"] = "1"

# Add hook directory to path
HOOK_DIR = Path.home() / ".claude" / "hooks"
sys.path.insert(0, str(HOOK_DIR))

# Also add project lib to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "lib"))

try:
    import allstar_bridge_hook as bridge
    BRIDGE_AVAILABLE = True
except (ImportError, SystemExit) as e:
    BRIDGE_AVAILABLE = False
    BRIDGE_IMPORT_ERROR = str(e)


@unittest.skipUnless(BRIDGE_AVAILABLE, f"allstar_bridge_hook not importable: {BRIDGE_IMPORT_ERROR if not BRIDGE_AVAILABLE else ''}")
class TestBridgeHookAgent(unittest.TestCase):
    """Tests for handle_agent() — spawn and termination signal detection."""

    def setUp(self):
        """Patch _api_post and _log_activity to avoid real HTTP calls."""
        self.mock_api = patch.object(bridge, "_api_post", return_value=True).start()
        self.mock_log = patch.object(bridge, "_log_activity").start()
        self.addCleanup(patch.stopall)

    def _make_agent_input(self, name, output):
        return {
            "tool_name": "Agent",
            "tool_input": {"name": name, "prompt": "Do something"},
            "tool_output": output,
        }

    def test_spawn_signal_sets_online(self):
        """Agent tool with 'Spawned successfully' in output sets roster online."""
        hook_input = self._make_agent_input("victoria", "Spawned successfully")
        bridge.handle_agent(hook_input)

        self.mock_api.assert_called_once_with(
            "/agents/teammate-1/update", {"status": "online"}
        )

    def test_spawn_running_signal_sets_online(self):
        """'running' in output (case-insensitive) also sets online."""
        hook_input = self._make_agent_input("bellucci", "Agent is now running in session")
        bridge.handle_agent(hook_input)

        self.mock_api.assert_called_once_with(
            "/agents/teammate-2/update", {"status": "online"}
        )

    def test_termination_signal_sets_offline(self):
        """Agent tool with 'was terminated' in output sets roster offline."""
        hook_input = self._make_agent_input("ara", "Process was terminated")
        bridge.handle_agent(hook_input)

        self.mock_api.assert_called_once_with(
            "/agents/teammate-3/update", {"status": "offline"}
        )

    def test_unknown_output_no_change(self):
        """Unknown output (no spawn/terminate signal) does NOT change roster status.

        CRITICAL: This verifies the safe default — arbitrary output must not
        accidentally toggle agent state.
        """
        hook_input = self._make_agent_input(
            "gloria",
            "Some verbose debug output that is over one hundred characters long and says nothing meaningful about agent state at all.",
        )
        bridge.handle_agent(hook_input)

        # No API call should be made for ambiguous output
        self.mock_api.assert_not_called()

    def test_short_output_no_change(self):
        """Short output without signals does not change status."""
        hook_input = self._make_agent_input("victoria", "OK")
        bridge.handle_agent(hook_input)
        self.mock_api.assert_not_called()

    def test_empty_output_no_change(self):
        """Empty output does not change status."""
        hook_input = self._make_agent_input("victoria", "")
        bridge.handle_agent(hook_input)
        self.mock_api.assert_not_called()

    def test_unknown_agent_name_skipped(self):
        """Agent name not in AGENT_MAP is silently skipped."""
        hook_input = self._make_agent_input("unknown-bot", "Spawned successfully")
        bridge.handle_agent(hook_input)
        self.mock_api.assert_not_called()


@unittest.skipUnless(BRIDGE_AVAILABLE, f"allstar_bridge_hook not importable")
class TestBridgeHookSendMessage(unittest.TestCase):
    """Tests for handle_send_message() — mirrors to ALLSTAR inbox."""

    def setUp(self):
        self.mock_api = patch.object(bridge, "_api_post", return_value=True).start()
        self.mock_log = patch.object(bridge, "_log_activity").start()
        self.addCleanup(patch.stopall)

    def test_send_message_mirrors_to_dashboard(self):
        """SendMessage tool call mirrors text message to ALLSTAR /api/send."""
        hook_input = {
            "tool_name": "SendMessage",
            "tool_input": {
                "to": "teammate-2",
                "message": "Starting workstream B now",
                "summary": "Starting B",
            },
            "tool_output": "Message sent",
            "agent_type": "teammate-1",
        }
        bridge.handle_send_message(hook_input)

        self.mock_api.assert_called_once()
        call_args = self.mock_api.call_args
        self.assertEqual(call_args[0][0], "/api/send")
        payload = call_args[0][1]
        self.assertIn("from", payload)
        self.assertIn("to", payload)
        self.assertIn("body", payload)
        self.assertEqual(payload["body"], "Starting workstream B now")

    def test_structured_message_skipped(self):
        """Structured protocol messages (dicts) are NOT mirrored."""
        hook_input = {
            "tool_name": "SendMessage",
            "tool_input": {
                "to": "teammate-1",
                "message": {"type": "shutdown_request", "reason": "done"},
            },
            "tool_output": "Sent",
        }
        bridge.handle_send_message(hook_input)
        self.mock_api.assert_not_called()

    def test_empty_message_skipped(self):
        """Empty string message is not mirrored."""
        hook_input = {
            "tool_name": "SendMessage",
            "tool_input": {"to": "teammate-1", "message": ""},
            "tool_output": "Sent",
        }
        bridge.handle_send_message(hook_input)
        self.mock_api.assert_not_called()

    def test_message_subject_truncated_to_80(self):
        """Subject field is truncated to 80 chars."""
        long_msg = "x" * 200
        hook_input = {
            "tool_name": "SendMessage",
            "tool_input": {"to": "teammate-1", "message": long_msg},
            "tool_output": "Sent",
        }
        bridge.handle_send_message(hook_input)
        payload = self.mock_api.call_args[0][1]
        self.assertLessEqual(len(payload.get("subject", "")), 80)


@unittest.skipUnless(BRIDGE_AVAILABLE, f"allstar_bridge_hook not importable")
class TestBridgeHookTaskCreate(unittest.TestCase):
    """Tests for handle_task_create() — mirrors to ALLSTAR taskboard."""

    def setUp(self):
        self.mock_api = patch.object(bridge, "_api_post", return_value=True).start()
        self.mock_log = patch.object(bridge, "_log_activity").start()
        self.addCleanup(patch.stopall)

    def test_task_create_mirrors_to_taskboard(self):
        """TaskCreate mirrors task to ALLSTAR /api/task/create."""
        hook_input = {
            "tool_name": "TaskCreate",
            "tool_input": {
                "description": "Implement git endpoints",
                "priority": "high",
                "owner": "gloria",
            },
            "tool_output": "Task created with id 42",
        }
        bridge.handle_task_create(hook_input)

        self.mock_api.assert_called_once()
        call_args = self.mock_api.call_args
        self.assertEqual(call_args[0][0], "/api/task/create")
        payload = call_args[0][1]
        self.assertIn("title", payload)
        self.assertIn("priority", payload)
        self.assertEqual(payload["priority"], "high")

    def test_task_create_resolves_owner(self):
        """Owner field is resolved through AGENT_MAP."""
        hook_input = {
            "tool_name": "TaskCreate",
            "tool_input": {
                "description": "Fix launchers",
                "owner": "victoria",
            },
            "tool_output": "",
        }
        bridge.handle_task_create(hook_input)
        payload = self.mock_api.call_args[0][1]
        # victoria maps to teammate-1
        self.assertEqual(payload.get("owner"), "teammate-1")

    def test_task_create_uses_title_field(self):
        """Falls back to 'title' field if 'description' not present."""
        hook_input = {
            "tool_name": "TaskCreate",
            "tool_input": {"title": "Via title field"},
            "tool_output": "",
        }
        bridge.handle_task_create(hook_input)
        payload = self.mock_api.call_args[0][1]
        self.assertEqual(payload["title"], "Via title field")


@unittest.skipUnless(BRIDGE_AVAILABLE, f"allstar_bridge_hook not importable")
class TestBridgeHookDispatch(unittest.TestCase):
    """Integration test — main() dispatch routes to correct handlers."""

    def setUp(self):
        self.mock_api = patch.object(bridge, "_api_post", return_value=True).start()
        self.mock_log = patch.object(bridge, "_log_activity").start()
        self.addCleanup(patch.stopall)

    def test_untracked_tool_exits_clean(self):
        """Untracked tools (Read, Write, etc.) are silently ignored."""
        hook_input = {
            "tool_name": "Read",
            "tool_input": {"file_path": "/tmp/test.py"},
            "tool_output": "file contents",
        }
        # Dispatching untracked tool should not call _api_post
        tool_name = hook_input.get("tool_name", "")
        if tool_name not in bridge.TRACKED_TOOLS:
            pass  # Would sys.exit(0) in main() — verify TRACKED_TOOLS excludes Read
        self.assertNotIn("Read", bridge.TRACKED_TOOLS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
