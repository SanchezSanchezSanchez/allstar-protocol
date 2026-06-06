# tests/test_file_endpoints.py
import json
import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))


def test_list_directory():
    """File listing returns dirs and files with metadata."""
    tmpdir = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmpdir, "subdir"))
    with open(os.path.join(tmpdir, "test.py"), "w") as f:
        f.write("print('hello')\n")
    with open(os.path.join(tmpdir, ".DS_Store"), "w") as f:
        f.write("")

    from file_browser import list_directory, set_allowed_roots
    set_allowed_roots([tmpdir])

    result = list_directory(tmpdir, depth=1)
    names = [e["name"] for e in result]

    assert "subdir" in names
    assert "test.py" in names
    assert ".DS_Store" not in names  # filtered

    shutil.rmtree(tmpdir)


def test_read_file():
    """File read returns content with line count."""
    tmpdir = tempfile.mkdtemp()
    filepath = os.path.join(tmpdir, "test.txt")
    with open(filepath, "w") as f:
        f.write("line1\nline2\nline3\n")

    from file_browser import read_file, set_allowed_roots
    set_allowed_roots([tmpdir])

    result = read_file(filepath)
    assert result["lines"] == 3
    assert "line1" in result["content"]

    shutil.rmtree(tmpdir)


def test_read_file_rejects_outside_roots():
    """File read rejects paths outside allowed roots."""
    from file_browser import read_file, set_allowed_roots
    set_allowed_roots(["/tmp/allowed_test_dir_xyz"])

    try:
        read_file("/etc/passwd")
        assert False, "Should have raised"
    except ValueError as e:
        assert "outside allowed" in str(e).lower()


def test_read_file_rejects_binary():
    """File read rejects binary files."""
    tmpdir = tempfile.mkdtemp()
    filepath = os.path.join(tmpdir, "binary.bin")
    with open(filepath, "wb") as f:
        f.write(b'\x00\x01\x02\x03' * 100)

    from file_browser import read_file, set_allowed_roots
    set_allowed_roots([tmpdir])

    try:
        read_file(filepath)
        assert False, "Should have raised"
    except ValueError as e:
        assert "binary" in str(e).lower()

    shutil.rmtree(tmpdir)
