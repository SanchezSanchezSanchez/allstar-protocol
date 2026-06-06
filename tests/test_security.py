# tests/test_security.py
"""
Security guard coverage for:
  - lib/file_browser.py: _validate_path, list_directory, read_file, move_file
  - lib/dashboard_server.py: agent name validation, auth token, path traversal guard
"""

import os
import sys
import shutil
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))


# ── file_browser security ────────────────────────────────────────────────────

class TestPathValidation(unittest.TestCase):
    """_validate_path() — path traversal and boundary enforcement."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        from file_browser import set_allowed_roots
        set_allowed_roots([self.tmpdir])

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        from file_browser import set_allowed_roots
        set_allowed_roots([str(Path(__file__).resolve().parent.parent)])

    def test_path_within_root_accepted(self):
        from file_browser import _validate_path
        subdir = Path(self.tmpdir) / "subdir"
        subdir.mkdir()
        result = _validate_path(str(subdir))
        self.assertEqual(result, subdir.resolve())

    def test_path_outside_root_rejected(self):
        from file_browser import _validate_path
        with self.assertRaises(ValueError) as ctx:
            _validate_path("/etc/passwd")
        self.assertIn("outside allowed", str(ctx.exception).lower())

    def test_path_traversal_rejected(self):
        from file_browser import _validate_path
        traversal = str(Path(self.tmpdir) / ".." / ".." / "etc" / "passwd")
        with self.assertRaises(ValueError):
            _validate_path(traversal)

    def test_root_itself_accepted(self):
        from file_browser import _validate_path
        result = _validate_path(self.tmpdir)
        self.assertEqual(result, Path(self.tmpdir).resolve())

    def test_tmp_dir_rejected_when_not_in_roots(self):
        from file_browser import _validate_path
        other_tmp = tempfile.mkdtemp()
        try:
            with self.assertRaises(ValueError):
                _validate_path(other_tmp)
        finally:
            shutil.rmtree(other_tmp)


class TestAddAllowedRoot(unittest.TestCase):
    """set_allowed_roots / add_allowed_root — boundary management."""

    def setUp(self):
        self.tmp1 = tempfile.mkdtemp()
        self.tmp2 = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp1, ignore_errors=True)
        shutil.rmtree(self.tmp2, ignore_errors=True)
        from file_browser import set_allowed_roots
        set_allowed_roots([str(Path(__file__).resolve().parent.parent)])

    def test_set_allowed_roots_replaces_existing(self):
        from file_browser import set_allowed_roots, _validate_path
        set_allowed_roots([self.tmp1])
        with self.assertRaises(ValueError):
            _validate_path(self.tmp2)

    def test_add_allowed_root_extends_list(self):
        from file_browser import set_allowed_roots, add_allowed_root, _validate_path
        set_allowed_roots([self.tmp1])
        add_allowed_root(self.tmp2)
        result = _validate_path(self.tmp2)
        self.assertEqual(result, Path(self.tmp2).resolve())

    def test_add_duplicate_root_no_error(self):
        from file_browser import set_allowed_roots, add_allowed_root
        set_allowed_roots([self.tmp1])
        add_allowed_root(self.tmp1)  # should not raise or duplicate
        add_allowed_root(self.tmp1)


class TestListDirectorySecurity(unittest.TestCase):
    """list_directory() — ignore patterns, depth, error cases."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        from file_browser import set_allowed_roots
        set_allowed_roots([self.tmpdir])

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        from file_browser import set_allowed_roots
        set_allowed_roots([str(Path(__file__).resolve().parent.parent)])

    def test_raises_on_non_directory(self):
        from file_browser import list_directory
        filepath = Path(self.tmpdir) / "file.txt"
        filepath.write_text("hello")
        with self.assertRaises(ValueError) as ctx:
            list_directory(str(filepath))
        self.assertIn("not a directory", str(ctx.exception).lower())

    def test_ignores_git_directory(self):
        from file_browser import list_directory
        (Path(self.tmpdir) / ".git").mkdir()
        (Path(self.tmpdir) / "legit.py").write_text("code")
        entries = list_directory(self.tmpdir)
        names = [e["name"] for e in entries]
        self.assertNotIn(".git", names)
        self.assertIn("legit.py", names)

    def test_ignores_pycache(self):
        from file_browser import list_directory
        (Path(self.tmpdir) / "__pycache__").mkdir()
        entries = list_directory(self.tmpdir)
        names = [e["name"] for e in entries]
        self.assertNotIn("__pycache__", names)

    def test_ignores_dotfiles_except_claude(self):
        from file_browser import list_directory
        (Path(self.tmpdir) / ".env").write_text("SECRET=xyz")
        (Path(self.tmpdir) / ".claude").mkdir()
        entries = list_directory(self.tmpdir)
        names = [e["name"] for e in entries]
        self.assertNotIn(".env", names)
        self.assertIn(".claude", names)

    def test_depth_clamped_to_max_3(self):
        from file_browser import list_directory
        result = list_directory(self.tmpdir, depth=99)
        self.assertIsInstance(result, list)

    def test_file_entries_have_size_and_modified(self):
        from file_browser import list_directory
        f = Path(self.tmpdir) / "data.json"
        f.write_text('{"x": 1}')
        entries = list_directory(self.tmpdir)
        file_entry = next(e for e in entries if e["name"] == "data.json")
        self.assertIn("size", file_entry)
        self.assertIn("modified", file_entry)

    def test_raises_on_path_outside_root(self):
        from file_browser import list_directory
        with self.assertRaises(ValueError):
            list_directory("/etc")


class TestReadFileSecurity(unittest.TestCase):
    """read_file() — size limits, binary rejection, path guard."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        from file_browser import set_allowed_roots
        set_allowed_roots([self.tmpdir])

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        from file_browser import set_allowed_roots
        set_allowed_roots([str(Path(__file__).resolve().parent.parent)])

    def test_valid_text_file(self):
        from file_browser import read_file
        f = Path(self.tmpdir) / "hello.txt"
        f.write_text("line1\nline2\n")
        result = read_file(str(f))
        self.assertEqual(result["lines"], 2)
        self.assertIn("line1", result["content"])

    def test_binary_file_rejected(self):
        from file_browser import read_file
        f = Path(self.tmpdir) / "binary.bin"
        f.write_bytes(b'\x00\x01\x02\x03' * 200)
        with self.assertRaises(ValueError) as ctx:
            read_file(str(f))
        self.assertIn("binary", str(ctx.exception).lower())

    def test_file_too_large_rejected(self):
        from file_browser import read_file
        f = Path(self.tmpdir) / "large.txt"
        f.write_bytes(b"x" * (100 * 1024 + 1))  # 100KB + 1 byte
        with self.assertRaises(ValueError) as ctx:
            read_file(str(f))
        self.assertIn("too large", str(ctx.exception).lower())

    def test_directory_path_rejected(self):
        from file_browser import read_file
        subdir = Path(self.tmpdir) / "adir"
        subdir.mkdir()
        with self.assertRaises(ValueError) as ctx:
            read_file(str(subdir))
        self.assertIn("not a file", str(ctx.exception).lower())

    def test_path_outside_root_rejected(self):
        from file_browser import read_file
        with self.assertRaises(ValueError):
            read_file("/etc/hostname")

    def test_exactly_100kb_accepted(self):
        from file_browser import read_file
        f = Path(self.tmpdir) / "exact.txt"
        f.write_bytes(b"a" * (100 * 1024))
        result = read_file(str(f))
        self.assertEqual(result["size"], 100 * 1024)


class TestMoveFileSecurity(unittest.TestCase):
    """move_file() — boundary enforcement, directory target handling."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        from file_browser import set_allowed_roots
        set_allowed_roots([self.tmpdir])

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        from file_browser import set_allowed_roots
        set_allowed_roots([str(Path(__file__).resolve().parent.parent)])

    def test_valid_move_within_root(self):
        from file_browser import move_file
        src = Path(self.tmpdir) / "source.txt"
        dst = Path(self.tmpdir) / "dest.txt"
        src.write_text("content")
        result = move_file(str(src), str(dst))
        self.assertEqual(result["status"], "ok")
        self.assertFalse(src.exists())
        self.assertTrue(dst.exists())

    def test_move_into_directory(self):
        from file_browser import move_file
        src = Path(self.tmpdir) / "source.txt"
        dst_dir = Path(self.tmpdir) / "subdir"
        dst_dir.mkdir()
        src.write_text("content")
        result = move_file(str(src), str(dst_dir))
        self.assertEqual(result["status"], "ok")
        self.assertTrue((dst_dir / "source.txt").exists())

    def test_src_does_not_exist_raises(self):
        from file_browser import move_file
        src = Path(self.tmpdir) / "ghost.txt"
        dst = Path(self.tmpdir) / "dest.txt"
        with self.assertRaises(ValueError) as ctx:
            move_file(str(src), str(dst))
        self.assertIn("does not exist", str(ctx.exception).lower())

    def test_src_outside_root_rejected(self):
        from file_browser import move_file
        dst = Path(self.tmpdir) / "dest.txt"
        with self.assertRaises(ValueError):
            move_file("/etc/passwd", str(dst))


# ── dashboard_server security ────────────────────────────────────────────────

class TestAgentNameSecurity(unittest.TestCase):
    """Extra injection patterns against _validate_agent_name."""

    def setUp(self):
        import dashboard_server as ds
        self.validate = ds._validate_agent_name

    def test_null_byte_injection(self):
        self.assertFalse(self.validate("agent\x00name"))

    def test_shell_injection_pattern(self):
        self.assertFalse(self.validate("$(rm -rf /)"))

    def test_newline_in_name(self):
        self.assertFalse(self.validate("agent\nname"))

    def test_dot_dot_slash_pattern(self):
        self.assertFalse(self.validate("../../../root"))

    def test_unicode_rejected(self):
        self.assertFalse(self.validate("agënt"))

    def test_at_sign_rejected(self):
        self.assertFalse(self.validate("agent@host"))


class TestTokenSecurity(unittest.TestCase):
    """Auth token properties — entropy, persistence, format."""

    def test_token_is_hex_string(self):
        import dashboard_server as ds
        tok = ds._AUTH_TOKEN
        try:
            int(tok, 16)
        except ValueError:
            self.fail(f"Token is not valid hex: {tok!r}")

    def test_token_length_64_chars(self):
        import dashboard_server as ds
        # secrets.token_hex(32) produces 64 hex chars
        self.assertEqual(len(ds._AUTH_TOKEN), 64)

    def test_empty_token_file_triggers_regeneration(self):
        import dashboard_server as ds
        with tempfile.TemporaryDirectory() as tmpdir:
            token_file = Path(tmpdir) / ".auth_token"
            token_file.write_text("   ")  # whitespace only
            from unittest.mock import patch
            with patch.object(ds, 'PROTOCOL_ROOT', Path(tmpdir)):
                tok = ds._load_or_create_token()
            self.assertEqual(len(tok), 64)

    def test_oserror_on_write_still_returns_token(self):
        import dashboard_server as ds
        with tempfile.TemporaryDirectory() as tmpdir:
            from unittest.mock import patch, mock_open
            with patch.object(ds, 'PROTOCOL_ROOT', Path(tmpdir)):
                with patch('pathlib.Path.write_text', side_effect=OSError("disk full")):
                    # Should not raise — catches OSError internally
                    tok = ds._load_or_create_token()
            self.assertIsNotNone(tok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
