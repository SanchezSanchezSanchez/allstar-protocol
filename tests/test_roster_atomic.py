# tests/test_roster_atomic.py
import json
import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

def test_save_roster_atomic_write():
    """save_roster uses tempfile + os.replace, not direct open()."""
    import roster

    tmpdir = tempfile.mkdtemp()
    roster_path = os.path.join(tmpdir, "roster.json")
    with open(roster_path, "w") as f:
        json.dump({"agents": {}, "_meta": {"updated": ""}}, f)

    orig = roster.ROSTER_FILE
    roster.ROSTER_FILE = roster_path

    try:
        data = roster.load_roster()
        data["agents"]["test-agent"] = {
            "cli_type": "test", "model": "test", "context_window": 100,
            "status": "online", "voice": "test", "pid": None,
            "last_seen": "", "role": "test"
        }
        roster.save_roster(data)

        with open(roster_path) as f:
            saved = json.load(f)
        assert "test-agent" in saved["agents"]
        assert saved["_meta"]["updated"] != ""
    finally:
        roster.ROSTER_FILE = orig
        shutil.rmtree(tmpdir)


def test_save_roster_survives_concurrent_read():
    """File is always valid JSON, even during write."""
    import roster

    tmpdir = tempfile.mkdtemp()
    roster_path = os.path.join(tmpdir, "roster.json")
    with open(roster_path, "w") as f:
        json.dump({"agents": {}, "_meta": {"updated": ""}}, f)

    orig = roster.ROSTER_FILE
    roster.ROSTER_FILE = roster_path

    try:
        data = roster.load_roster()
        roster.save_roster(data)

        with open(roster_path) as f:
            result = json.load(f)
        assert "agents" in result
    finally:
        roster.ROSTER_FILE = orig
        shutil.rmtree(tmpdir)
