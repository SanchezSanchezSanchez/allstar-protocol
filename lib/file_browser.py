# lib/file_browser.py
"""File browser for CARNALLSTARS3X dashboard.

Provides directory listing and file reading with security validation.
All paths must be within configured allowed roots.
"""

import os
import json
import threading
from pathlib import Path
from typing import Optional

_allowed_roots: list[str] = [str(Path(__file__).resolve().parent.parent)]
_roots_lock = threading.Lock()

IGNORE_PATTERNS = {
    ".git", "node_modules", "__pycache__", ".DS_Store",
    ".pyc", ".pyo", ".egg-info", ".tox", ".venv", "venv",
}

MAX_FILE_SIZE = 100 * 1024  # 100KB
MAX_DEPTH = 3


def set_allowed_roots(roots: list[str]):
    """Set the allowed root directories for file browsing."""
    global _allowed_roots
    with _roots_lock:
        _allowed_roots = [str(Path(r).resolve()) for r in roots]


def add_allowed_root(root: str):
    """Add an additional allowed root."""
    resolved = str(Path(root).resolve())
    with _roots_lock:
        if resolved not in _allowed_roots:
            _allowed_roots.append(resolved)


def _validate_path(path: str) -> Path:
    """Validate that a path is within allowed roots."""
    resolved = Path(path).resolve()
    with _roots_lock:
        roots_snapshot = list(_allowed_roots)
    for root in roots_snapshot:
        if resolved.is_relative_to(Path(root)):
            return resolved
    raise ValueError(f"Path outside allowed roots: {path}")


def list_directory(path: str, depth: int = 1) -> list[dict]:
    """List directory contents with metadata.

    Returns list of {name, type, size, modified} dicts.
    Filters out ignored patterns. Max depth 3.
    """
    resolved = _validate_path(path)
    if not resolved.is_dir():
        raise ValueError(f"Not a directory: {path}")

    depth = min(depth, MAX_DEPTH)
    entries = []

    try:
        for item in sorted(resolved.iterdir()):
            if item.name in IGNORE_PATTERNS:
                continue
            if item.name.startswith(".") and item.name != ".claude":
                continue

            entry = {
                "name": item.name,
                "type": "dir" if item.is_dir() else "file",
                "path": str(item),
            }

            if item.is_file():
                try:
                    stat = item.stat()
                    entry["size"] = stat.st_size
                    entry["modified"] = stat.st_mtime
                except OSError:
                    entry["size"] = 0
                    entry["modified"] = 0

            entries.append(entry)
    except PermissionError:
        pass

    return entries


def read_file(path: str) -> dict:
    """Read file contents with validation.

    Returns {content, size, lines}.
    Rejects binary files and files over 100KB.
    """
    resolved = _validate_path(path)
    if not resolved.is_file():
        raise ValueError(f"Not a file: {path}")

    size = resolved.stat().st_size
    if size > MAX_FILE_SIZE:
        raise ValueError(f"File too large: {size} bytes (max {MAX_FILE_SIZE})")

    # Binary check: read first 512 bytes
    with open(resolved, "rb") as f:
        header = f.read(512)
    if b'\x00' in header:
        raise ValueError("Binary file — cannot display")

    # Read as text
    with open(resolved, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    lines = content.count("\n")

    return {
        "content": content,
        "size": size,
        "lines": lines,
    }


def move_file(src: str, dst: str) -> dict:
    """Move a file or directory. Both src and dst must be within allowed roots.

    Uses shutil.move() which works across filesystems (unlike os.rename).
    """
    import shutil

    src_resolved = _validate_path(src)
    dst_resolved = _validate_path(dst)

    if not src_resolved.exists():
        raise ValueError(f"Source does not exist: {src}")

    # If dst is a directory, move into it
    if dst_resolved.is_dir():
        dst_resolved = dst_resolved / src_resolved.name

    # Validate the final destination is still in allowed roots
    final_dst = Path(str(dst_resolved)).resolve()
    with _roots_lock:
        roots_snapshot = list(_allowed_roots)
    in_root = any(final_dst.is_relative_to(Path(r)) for r in roots_snapshot)
    if not in_root:
        raise ValueError(f"Destination outside allowed roots: {dst}")

    shutil.move(str(src_resolved), str(final_dst))
    return {"status": "ok", "src": str(src_resolved), "dst": str(final_dst)}
