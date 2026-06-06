"""
PTY Manager — Single-session PTY subprocess manager for Carnal Code integration.
Stdlib only: pty, os, select, threading, fcntl, termios, signal, collections.
"""

import collections
import fcntl
import os
import pty
import signal
import struct
import termios
import threading


class PTYManager:
    """Single-session PTY manager. One active session at a time."""

    def __init__(self):
        self.pid = None
        self.master_fd = None
        self.ended = False
        self.output_buffer = collections.deque(maxlen=50000)
        self._lock = threading.Lock()
        self._reader_thread = None

    def start(self, provider="ollama", model="llama3.2:latest", cols=80, rows=24):
        """Fork a PTY running carnal with the given provider/model."""
        if self.is_alive():
            raise RuntimeError("session_active")

        # Reset state
        self.ended = False
        self.output_buffer.clear()

        # Find carnal binary
        carnal_path = None
        for p in ["/opt/homebrew/bin/carnal", "/usr/local/bin/carnal"]:
            if os.path.exists(p):
                carnal_path = p
                break
        if not carnal_path:
            # Try PATH
            import shutil
            carnal_path = shutil.which("carnal")
        if not carnal_path:
            raise FileNotFoundError("carnal_not_found")

        # Build environment
        env = os.environ.copy()
        env["TERM"] = "xterm-256color"
        env["COLUMNS"] = str(cols)
        env["LINES"] = str(rows)
        env["CARNAL_TUI"] = "1"

        # Build command
        cmd = [carnal_path, "--provider", provider, "--model", model]

        pid, fd = pty.fork()
        if pid == 0:
            # Child process
            os.execvpe(carnal_path, cmd, env)
        else:
            # Parent process
            self.pid = pid
            self.master_fd = fd

            # Set initial window size
            self.resize(cols, rows)

            # Start background reader
            self._reader_thread = threading.Thread(target=self._reader, daemon=True)
            self._reader_thread.start()

            return pid

    def _reader(self):
        """Background thread: drain PTY output into buffer."""
        while True:
            try:
                data = os.read(self.master_fd, 4096)
                if not data:
                    # EOF
                    self.ended = True
                    with self._lock:
                        self.output_buffer.append(b"__PTY_EOF__")
                    break
                with self._lock:
                    self.output_buffer.append(data)
            except OSError:
                # fd closed or process terminated
                self.ended = True
                with self._lock:
                    self.output_buffer.append(b"__PTY_EOF__")
                break

    def drain(self):
        """Atomically drain and return all buffered output."""
        with self._lock:
            items = list(self.output_buffer)
            self.output_buffer.clear()
            return items

    def write(self, data):
        """Write data to the PTY (keystrokes from browser)."""
        if self.master_fd is not None:
            os.write(self.master_fd, data)

    def resize(self, cols, rows):
        """Resize the PTY window."""
        if self.master_fd is not None:
            fcntl.ioctl(
                self.master_fd,
                termios.TIOCSWINSZ,
                struct.pack("HHHH", rows, cols, 0, 0),
            )

    def is_alive(self):
        """Check if the PTY session is still running."""
        if self.pid is None:
            return False
        if self.ended:
            return False
        # Check if process still exists
        try:
            os.kill(self.pid, 0)
            return True
        except OSError:
            self.ended = True
            return False

    def kill(self):
        """Kill the PTY session."""
        if self.pid is not None:
            try:
                os.kill(self.pid, signal.SIGTERM)
                os.waitpid(self.pid, 0)
            except (OSError, ChildProcessError):
                pass
            try:
                if self.master_fd is not None:
                    os.close(self.master_fd)
            except OSError:
                pass
            self.pid = None
            self.master_fd = None
            self.ended = True
            self.output_buffer.clear()

    def status(self):
        """Return current session status."""
        return {
            "alive": self.is_alive(),
            "pid": self.pid,
            "ended": self.ended,
            "buffer_size": len(self.output_buffer),
        }
