#!/usr/bin/env python3
"""
ALLSTAR PROTOCOL — Dashboard API Server

REST API + static HTML server for the ALLSTAR team dashboard.
Python stdlib only (http.server + json). Port 7777.

Endpoints:
    GET  /                    → serves dashboard.html
    GET  /api/status          → combined status (roster + tasks + processes + activity count)
    GET  /api/roster          → roster.json data + computed total_context
    GET  /api/tasks           → taskboard.json tasks list
    GET  /api/messages/{agent}→ inbox messages for that agent
    GET  /api/logs/{agent}    → last 50 lines of .pids/{agent}.log
    GET  /api/activity        → last 100 activity_log.jsonl entries
    POST /api/send            → send message: {from, to, type, subject, body}
    POST /api/speak           → speak as agent: {agent, message}
    POST /api/launch          → launch CLI: {cli, agent, task}
    POST /api/shutdown/{agent}→ shutdown an agent
    GET  /api/open            → open file/URL (same as POST, convenience)
    POST /api/open            → open file in Finder or URL in browser: {path}
    GET  /api/prompts         → list saved prompts from prompts.json
    POST /api/prompts         → save prompts to prompts.json

Usage:
    python dashboard_server.py              # foreground
    python dashboard_server.py &            # background
    python dashboard_server.py --port 8888  # custom port
"""

import json
import os
import re
import signal
import sys
import threading
import time
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn

_SAFE_AGENT_RE = re.compile(r'^[a-zA-Z0-9_-]+$')


def _validate_agent_name(name):
    if not name or not _SAFE_AGENT_RE.match(name) or len(name) > 64:
        return False
    return True

# Add lib/ to path for sibling imports
LIB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB_DIR))

PROTOCOL_ROOT = LIB_DIR.parent
DASHBOARD_HTML = PROTOCOL_ROOT / "dashboard.html"
PIDS_DIR = PROTOCOL_ROOT / ".pids"

# Lazy imports to avoid circular issues at module level
_modules = {}

def _get_module(name):
    """Lazy-load sibling modules on first use."""
    if name not in _modules:
        if name == "roster":
            import roster as mod
        elif name == "taskboard":
            import taskboard as mod
        elif name == "message_bus":
            import message_bus as mod
        elif name == "voice_router":
            import voice_router as mod
        elif name == "cli_launcher":
            import cli_launcher as mod
        elif name == "activity_log":
            import activity_log as mod
        else:
            raise ImportError(f"Unknown module: {name}")
        _modules[name] = mod
    return _modules[name]


def _load_or_create_token() -> str:
    """Read auth token from .auth_token file, creating one if absent."""
    import secrets
    token_file = PROTOCOL_ROOT / ".auth_token"
    if token_file.exists():
        try:
            tok = token_file.read_text().strip()
            if tok:
                return tok
        except OSError:
            pass
    # Generate and persist a new token
    tok = secrets.token_hex(32)
    try:
        token_file.write_text(tok + "\n")
        token_file.chmod(0o600)
    except OSError:
        pass
    return tok


# Cached token — loaded once at server start
_AUTH_TOKEN: str = _load_or_create_token()

# Global PTY manager — one session at a time
from pty_manager import PTYManager
_pty_manager = PTYManager()


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the dashboard API."""

    def _check_auth(self) -> bool:
        """Return True if request is authorized.

        Loopback addresses (127.0.0.1, ::1) are always allowed.
        Remote clients must supply: Authorization: Bearer <token>
        """
        client_ip = self.client_address[0]
        if client_ip in ("127.0.0.1", "::1", "localhost"):
            return True
        auth_header = self.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[len("Bearer "):].strip()
            return token == _AUTH_TOKEN
        return False

    def _send_json(self, data, status=200):
        """Send a JSON response with CORS headers."""
        body = json.dumps(data, indent=2, default=str).encode()
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, content, status=200):
        """Send an HTML response."""
        body = content.encode() if isinstance(content, str) else content
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message, status=400):
        """Send a JSON error response."""
        self._send_json({"error": message}, status=status)

    def _cors_headers(self):
        """Add CORS headers to response."""
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _read_body(self) -> dict:
        """Read and parse JSON request body."""
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw)

    def _parse_path(self):
        """Parse the request path and return (path, query_params)."""
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        return parsed.path, params

    # ── Route dispatch ───────────────────────────────────────────

    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def do_GET(self):
        if not self._check_auth():
            self._send_error_json("Unauthorized", 401)
            return
        path, params = self._parse_path()

        try:
            if path == "/":
                self._handle_dashboard()
            elif path in ("/manifest.json", "/sw.js") or path.startswith("/icon-"):
                self._handle_static(path)
            elif path == "/api/events":
                self._handle_sse()
                return  # SSE handler manages its own response lifecycle
            elif path == "/api/status":
                self._handle_status()
            elif path in ("/api/roster", "/agents"):
                self._handle_agents_list()
            elif path in ("/api/tasks", "/tasks"):
                self._handle_tasks_list()
            elif path.startswith("/api/messages/"):
                agent = path.split("/api/messages/", 1)[1]
                self._handle_messages(agent)
            elif path.startswith("/agents/") and path.endswith("/inbox"):
                # /agents/{name}/inbox
                agent = path.split("/agents/", 1)[1].rsplit("/inbox", 1)[0]
                self._handle_agent_inbox(agent)
            elif path.startswith("/agents/") and path.endswith("/log"):
                # /agents/{name}/log
                agent = path.split("/agents/", 1)[1].rsplit("/log", 1)[0]
                self._handle_logs(agent)
            elif path.startswith("/agents/") and not path.endswith("/"):
                # /agents/{name} — single agent info
                agent = path.split("/agents/", 1)[1]
                self._handle_agent_single(agent)
            elif path.startswith("/api/logs/"):
                agent = path.split("/api/logs/", 1)[1]
                self._handle_logs(agent)
            elif path == "/api/chat":
                self._handle_chat()
            elif path in ("/api/activity", "/activity"):
                self._handle_activity_list(params)
            elif path == "/api/outbox":
                self._handle_outbox_list()
            elif path.startswith("/api/outbox/"):
                task_id = path.split("/api/outbox/", 1)[1]
                self._handle_outbox_get(task_id)
            elif path == "/api/sessions":
                self._handle_sessions_list()
            elif path == "/api/esco/status":
                self._handle_esco_status()
            elif path == "/api/esco/feed":
                self._handle_esco_feed()
            elif path == "/api/esco/toggle":
                self._handle_esco_toggle()
            elif path == "/api/git/status":
                self._handle_git_status()
            elif path == "/api/git/log":
                self._handle_git_log()
            elif path == "/api/open":
                self._handle_open()
            elif path == "/api/prompts":
                self._handle_prompts_list()
            elif path == "/api/health":
                self._handle_health()
            elif path == "/api/listener/status":
                self._handle_listener_status()
            elif path == "/api/files/list":
                self._handle_files_list()
            elif path == "/api/files/read":
                self._handle_files_read()
            elif path == "/api/git/diff":
                self._handle_git_diff()
            elif path == "/api/plan/list":
                self._handle_plan_list()
            elif path == "/api/feed/ai-news":
                self._handle_feed_news()
            elif path == "/api/feed/model-suggestions":
                self._handle_feed_models()
            elif path == "/api/pty/output":
                self._handle_pty_output()
                return
            else:
                self._send_error_json("Not found", 404)
        except Exception as e:
            self._send_error_json(str(e), 500)

    def do_POST(self):
        if not self._check_auth():
            self._send_error_json("Unauthorized", 401)
            return
        path, _ = self._parse_path()

        try:
            if path in ("/api/send", "/send"):
                self._handle_send()
            elif path in ("/api/speak", "/speak"):
                self._handle_speak()
            elif path in ("/api/launch", "/launch"):
                self._handle_launch()
            elif path.startswith("/api/shutdown/"):
                agent = path.split("/api/shutdown/", 1)[1]
                self._handle_shutdown(agent)
            elif path.startswith("/shutdown/"):
                agent = path.split("/shutdown/", 1)[1]
                self._handle_shutdown(agent)
            elif path.startswith("/agents/") and path.endswith("/update"):
                agent = path.split("/agents/", 1)[1].rsplit("/update", 1)[0]
                self._handle_agent_update(agent)
            elif path == "/api/task/update":
                self._handle_task_update()
            elif path == "/api/task/create":
                self._handle_task_create()
            elif path == "/action/broadcast":
                self._handle_broadcast()
            elif path == "/action/status":
                self._handle_action_status()
            elif path == "/action/shutdown_all":
                self._handle_shutdown_all()
            elif path == "/api/session/save":
                self._handle_session_save()
            elif path == "/api/session/load":
                self._handle_session_load()
            elif path == "/api/task/delete":
                self._handle_task_delete()
            elif path == "/api/esco/toggle":
                self._handle_esco_toggle()
            elif path == "/api/upload":
                self._handle_upload()
            elif path == "/api/outbox/drop":
                self._handle_outbox_drop()
            elif path == "/api/clear/chat":
                self._handle_clear_chat()
            elif path == "/api/clear/activity":
                self._handle_clear_activity()
            elif path == "/api/open":
                self._handle_open()
            elif path == "/api/prompts":
                self._handle_prompts_save()
            elif path == "/api/deploy":
                self._handle_bulk_deploy()
            elif path == "/api/listener/start":
                self._handle_listener_start()
            elif path == "/api/listener/stop":
                self._handle_listener_stop()
            elif path == "/api/agents/register":
                self._handle_agent_register()
            elif path == "/api/agents/deregister":
                self._handle_agent_deregister()
            elif path == "/api/plan/load":
                self._handle_plan_load()
            elif path == "/api/plan/deploy":
                self._handle_plan_deploy()
            elif path == "/api/task/progress":
                self._handle_task_progress()
            elif path == "/api/task/review":
                self._handle_task_review()
            elif path == "/api/files/move":
                self._handle_files_move()
            elif path == "/api/terminal/open":
                self._handle_terminal_open()
            elif path == "/api/pty/start":
                self._handle_pty_start()
            elif path == "/api/pty/input":
                self._handle_pty_input()
            elif path == "/api/pty/resize":
                self._handle_pty_resize()
            elif path == "/api/pty/kill":
                self._handle_pty_kill()
            else:
                self._send_error_json("Not found", 404)
        except json.JSONDecodeError:
            self._send_error_json("Invalid JSON body", 400)
        except Exception as e:
            self._send_error_json(str(e), 500)

    # ── GET handlers ─────────────────────────────────────────────

    def _handle_static(self, path):
        """Serve static PWA files (manifest, service worker, icons)."""
        # Strip leading slash, resolve against protocol root
        filename = path.lstrip("/")
        filepath = PROTOCOL_ROOT / filename
        if not filepath.exists() or not filepath.is_file():
            self._send_error_json("Not found", 404)
            return
        # Content type mapping
        ext = filepath.suffix.lower()
        content_types = {
            ".json": "application/json",
            ".js": "application/javascript",
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
        }
        ctype = content_types.get(ext, "application/octet-stream")
        content = filepath.read_bytes()
        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(content)))
        if ext == ".js" and "sw" in filename:
            self.send_header("Service-Worker-Allowed", "/")
        self.end_headers()
        self.wfile.write(content)

    def _handle_dashboard(self):
        """Serve the dashboard HTML file with auth token injected."""
        if not DASHBOARD_HTML.exists():
            self._send_html(
                "<html><body><h1>ALLSTAR Dashboard</h1>"
                "<p>dashboard.html not found. Place it in lib/</p>"
                "</body></html>"
            )
            return
        content = DASHBOARD_HTML.read_text()
        # Inject auth token as a meta tag so the frontend can read it
        token_meta = f'<meta name="allstar-token" content="{_AUTH_TOKEN}">'
        if "<head>" in content:
            content = content.replace("<head>", f"<head>\n    {token_meta}", 1)
        elif "<HEAD>" in content:
            content = content.replace("<HEAD>", f"<HEAD>\n    {token_meta}", 1)
        else:
            content = token_meta + "\n" + content
        self._send_html(content)

    def _handle_status(self):
        """Combined status: roster + tasks + processes + activity count."""
        roster_mod = _get_module("roster")
        taskboard_mod = _get_module("taskboard")
        activity_mod = _get_module("activity_log")
        launcher_mod = _get_module("cli_launcher")

        roster_data = roster_mod.load_roster()
        agents = roster_data.get("agents", {})
        online = {k: v for k, v in agents.items() if v["status"] in ("online", "busy")}
        total_context = sum(a["context_window"] for a in online.values())

        tasks = taskboard_mod.list_tasks()
        task_counts = {}
        for t in tasks:
            s = t["status"]
            task_counts[s] = task_counts.get(s, 0) + 1

        running = launcher_mod.list_running()

        self._send_json({
            "agents_total": len(agents),
            "agents_online": len(online),
            "total_context": total_context,
            "tasks": task_counts,
            "tasks_total": len(tasks),
            "processes_alive": sum(1 for p in running if p.get("alive")),
            "processes_total": len(running),
            "activity_count": activity_mod.activity_count(),
        })

    def _handle_roster(self):
        """Return roster data with computed total_context."""
        roster_mod = _get_module("roster")
        data = roster_mod.load_roster()
        agents = data.get("agents", {})
        online = {k: v for k, v in agents.items() if v["status"] in ("online", "busy")}
        total_context = sum(a["context_window"] for a in online.values())

        self._send_json({
            "agents": agents,
            "total_context": total_context,
            "meta": data.get("_meta", {}),
        })

    def _handle_agents_list(self):
        """Return roster as ARRAY (for frontend compatibility)."""
        roster_mod = _get_module("roster")
        data = roster_mod.load_roster()
        agents = data.get("agents", {})
        # Convert dict to array with name field
        agent_list = []
        for name, info in agents.items():
            agent_list.append({"name": name, **info})
        self._send_json(agent_list)

    def _handle_agent_single(self, agent):
        """Return single agent info."""
        roster_mod = _get_module("roster")
        data = roster_mod.load_roster()
        agents = data.get("agents", {})
        if agent in agents:
            self._send_json({"name": agent, **agents[agent]})
        else:
            self._send_error_json(f"Agent '{agent}' not found", 404)

    def _handle_agent_inbox(self, agent):
        """Return agent inbox as array (for frontend)."""
        bus = _get_module("message_bus")
        messages = bus.read_inbox(agent, unread_only=False)
        for m in messages:
            m.pop("_file", None)
        self._send_json(messages)

    def _handle_tasks(self):
        """Return taskboard tasks list (wrapped)."""
        taskboard_mod = _get_module("taskboard")
        tasks = taskboard_mod.list_tasks()
        self._send_json({"tasks": tasks, "count": len(tasks)})

    def _handle_tasks_list(self):
        """Return tasks as ARRAY with frontend-expected fields."""
        taskboard_mod = _get_module("taskboard")
        tasks = taskboard_mod.list_tasks()
        # Map title→subject for frontend compatibility
        for t in tasks:
            t["subject"] = t.get("title", t.get("subject", ""))
        self._send_json(tasks)

    def _handle_messages(self, agent):
        """Return inbox messages for an agent."""
        if not agent:
            self._send_error_json("Agent name required", 400)
            return
        bus = _get_module("message_bus")
        # Read all messages (not just unread) for dashboard viewing
        messages = bus.read_inbox(agent, unread_only=False)
        # Strip internal _file field
        for m in messages:
            m.pop("_file", None)
        self._send_json({"agent": agent, "messages": messages, "count": len(messages)})

    def _handle_logs(self, agent):
        """Return last 50 lines of an agent's log file."""
        if not agent:
            self._send_error_json("Agent name required", 400)
            return
        log_path = PIDS_DIR / f"{agent}.log"
        if not log_path.exists():
            self._send_json({"agent": agent, "lines": [], "error": "No log file found"})
            return
        try:
            content = log_path.read_text()
            lines = content.splitlines()[-50:]
            self._send_json({"agent": agent, "lines": lines, "count": len(lines)})
        except OSError as e:
            self._send_error_json(f"Failed to read log: {e}", 500)

    def _handle_activity(self, limit=100):
        """Return last N activity log entries (wrapped)."""
        activity_mod = _get_module("activity_log")
        entries = activity_mod.read_activity(limit=limit)
        self._send_json({"entries": entries, "count": len(entries)})

    def _handle_activity_list(self, params=None):
        """Return activity entries as ARRAY (for frontend), with optional filtering."""
        if params is None:
            params = {}
        activity_mod = _get_module("activity_log")

        agent = params.get("agent", [None])[0]
        action = params.get("action", [None])[0]
        level = params.get("level", [None])[0]
        since = params.get("since", [None])[0]
        limit = int(params.get("limit", [100])[0])

        # Use filtered read if any filter is active, otherwise use plain read
        if any([agent, action, level, since]):
            entries = activity_mod.read_activity_filtered(
                agent=agent, action=action, level=level, since=since, limit=limit
            )
        else:
            entries = activity_mod.read_activity(limit=limit)

        # Add id field for frontend dedup
        for i, e in enumerate(entries):
            e["id"] = i + 1
        self._send_json(entries)

    def _handle_health(self):
        """System health check — voice server, dashboard, ESCO."""
        import urllib.request

        # Voice server
        voice_status = "down"
        try:
            req = urllib.request.urlopen("http://127.0.0.1:5050/health", timeout=2)
            if req.status == 200:
                voice_status = "ok"
        except Exception:
            pass

        # ESCO
        esco_status = "inactive"
        esco_pid_file = PIDS_DIR / "esco.pid"
        if esco_pid_file.exists():
            try:
                pid = int(esco_pid_file.read_text().strip())
                os.kill(pid, 0)
                esco_status = "active"
            except (ValueError, ProcessLookupError, PermissionError):
                pass

        self._send_json({
            "voice": voice_status,
            "dashboard": "ok",
            "esco": esco_status,
        })

    # ── POST handlers ────────────────────────────────────────────

    def _handle_send(self):
        """Send a message via message bus."""
        body = self._read_body()
        required = ("from", "to", "type", "subject")
        missing = [k for k in required if k not in body]
        if missing:
            self._send_error_json(f"Missing fields: {', '.join(missing)}")
            return

        bus = _get_module("message_bus")
        path = bus.send_message(
            from_agent=body["from"],
            to_agent=body["to"],
            msg_type=body["type"],
            subject=body["subject"],
            body=body.get("body", ""),
            metadata=body.get("metadata"),
        )

        # Log the activity
        activity_mod = _get_module("activity_log")
        activity_mod.log_activity(
            body["from"], "message_sent",
            f"To {body['to']}: {body['subject']}"
        )

        self._send_json({"ok": True, "path": str(path)})

    def _handle_speak(self):
        """Speak a message via voice router."""
        body = self._read_body()
        if "agent" not in body or "message" not in body:
            self._send_error_json("Missing 'agent' and/or 'message'")
            return

        voice = _get_module("voice_router")
        ok = voice.speak(body["agent"], body["message"])

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity(
            body["agent"], "spoke",
            body["message"][:80]
        )

        self._send_json({"ok": ok, "agent": body["agent"]})

    def _handle_launch(self):
        """Launch an external CLI agent."""
        body = self._read_body()
        if "cli" not in body or "task" not in body:
            self._send_error_json("Missing 'cli' and/or 'task'")
            return

        launcher = _get_module("cli_launcher")
        agent_name = body.get("agent", body["cli"])
        result = launcher.launch(body["cli"], agent_name, body["task"])

        activity_mod = _get_module("activity_log")
        if "error" in result:
            activity_mod.log_activity(agent_name, "launch_failed", result["error"], level="error")
        else:
            activity_mod.log_activity(agent_name, "launched", f"via {body['cli']}")

        self._send_json(result)

    def _handle_shutdown(self, agent):
        """Shutdown an agent by sending a shutdown message + killing process."""
        if not agent:
            self._send_error_json("Agent name required", 400)
            return

        results = {}

        # Send shutdown message via bus
        try:
            bus = _get_module("message_bus")
            bus.send_message(
                from_agent="dashboard",
                to_agent=agent,
                msg_type="shutdown",
                subject="Shutdown requested",
                body="Shutdown initiated from dashboard",
            )
            results["message_sent"] = True
        except Exception as e:
            results["message_sent"] = False
            results["message_error"] = str(e)

        # Kill the process if tracked
        try:
            launcher = _get_module("cli_launcher")
            kill_result = launcher.kill_agent(agent)
            results["process"] = kill_result
        except Exception as e:
            results["process"] = {"error": str(e)}

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "agent_shutdown", f"Shutdown {agent}", level="warn")

        self._send_json({"agent": agent, **results})

    def _handle_chat(self):
        """Return all messages from all inboxes, sorted chronologically."""
        import os
        inbox_root = PROTOCOL_ROOT / "inbox"
        all_messages = []
        if inbox_root.exists():
            for agent_dir in inbox_root.iterdir():
                if not agent_dir.is_dir():
                    continue
                for msg_file in agent_dir.glob("*.json"):
                    try:
                        import json as _json
                        msg = _json.loads(msg_file.read_text())
                        msg.pop("_file", None)
                        all_messages.append(msg)
                    except Exception:
                        continue
        # Sort by timestamp
        all_messages.sort(key=lambda m: m.get("timestamp", ""))
        # Limit to last 100
        all_messages = all_messages[-100:]
        self._send_json({"messages": all_messages, "count": len(all_messages)})

    def _handle_git_status(self):
        """GET /api/git/status — current branch and working tree changes."""
        import subprocess
        try:
            result = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(PROTOCOL_ROOT), capture_output=True, text=True, timeout=10
            )
            branch = subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=str(PROTOCOL_ROOT), capture_output=True, text=True, timeout=5
            )
            changes = result.stdout.strip().split("\n") if result.stdout.strip() else []
            self._send_json({
                "branch": branch.stdout.strip(),
                "changes": changes,
            })
        except Exception as e:
            self._send_error_json(f"git status failed: {e}", 500)

    def _handle_git_log(self):
        """GET /api/git/log — last 15 commits as [{hash, message}]."""
        import subprocess
        try:
            result = subprocess.run(
                ["git", "log", "--oneline", "-15"],
                cwd=str(PROTOCOL_ROOT), capture_output=True, text=True, timeout=10
            )
            commits = []
            for line in result.stdout.strip().split("\n"):
                if line:
                    parts = line.split(" ", 1)
                    commits.append({
                        "hash": parts[0],
                        "message": parts[1] if len(parts) > 1 else "",
                    })
            self._send_json(commits)
        except Exception as e:
            self._send_error_json(f"git log failed: {e}", 500)

    def _handle_outbox_list(self):
        """List all files in outbox/, parsed as {task_id}_{agent}.{fmt}."""
        outbox = PROTOCOL_ROOT / "outbox"
        results = []
        if outbox.exists():
            for f in sorted(outbox.iterdir()):
                if f.name.startswith(".") or f.suffix not in (".md", ".json"):
                    continue
                stem = f.stem
                parts = stem.split("_", 1)
                if len(parts) != 2:
                    continue
                task_id, agent = parts
                results.append({
                    "task_id": task_id,
                    "agent": agent,
                    "format": f.suffix.lstrip("."),
                    "filename": f.name,
                    "size": f.stat().st_size,
                    "modified": f.stat().st_mtime,
                })
        self._send_json({"results": results, "count": len(results)})

    def _handle_outbox_get(self, task_id: str):
        """Return the content of a specific outbox result by task_id."""
        if not task_id:
            self._send_error_json("task_id required", 400)
            return
        bus = _get_module("message_bus")
        results = bus.collect_results(task_id=task_id)
        if not results:
            self._send_error_json(f"No results for task '{task_id}'", 404)
            return
        self._send_json({"task_id": task_id, "results": results, "count": len(results)})

    def _handle_outbox_drop(self):
        """POST /api/outbox/drop — calls message_bus.drop_result()."""
        body = self._read_body()
        agent = body.get("agent", "").strip()
        task_id = body.get("task_id", "").strip()
        content = body.get("content", "")
        fmt = body.get("format", "md")
        if not agent or not task_id:
            self._send_error_json("agent and task_id required")
            return
        bus = _get_module("message_bus")
        path = bus.drop_result(agent_name=agent, task_id=task_id, content=content, fmt=fmt)
        self._send_json({"ok": True, "path": str(path)})

    def _handle_task_update(self):
        """Update a task's status from the dashboard."""
        body = self._read_body()
        task_id = body.get("task_id")
        status = body.get("status")
        if not task_id:
            self._send_error_json("task_id required")
            return
        taskboard = _get_module("taskboard")
        try:
            task = taskboard.update_task(
                int(task_id),
                status=status,
                owner=body.get("owner"),
            )
            activity_mod = _get_module("activity_log")
            activity_mod.log_activity(
                "dashboard", "task_updated",
                f"Task [{task_id}] → {status}"
            )
            self._send_json({"ok": True, "task": task})
        except ValueError as e:
            self._send_error_json(str(e))

    def _handle_task_create(self):
        """Create a new task from the dashboard."""
        body = self._read_body()
        title = body.get("title", "").strip()
        if not title:
            self._send_error_json("Title required")
            return
        taskboard = _get_module("taskboard")
        task = taskboard.create_task(
            title=title,
            description=body.get("description", ""),
            priority=body.get("priority", "medium"),
            owner=body.get("owner", ""),
            dependencies=body.get("dependencies", []),
        )
        activity_mod = _get_module("activity_log")
        activity_mod.log_activity(
            "dashboard", "task_created",
            f"Task [{task['task_id']}]: {title}" + (f" → {body.get('owner')}" if body.get('owner') else "")
        )
        self._send_json({"ok": True, "task": task})

    def _handle_agent_update(self, agent):
        """Update agent roster fields (model, context_window, status)."""
        body = self._read_body()
        roster_mod = _get_module("roster")
        data = roster_mod.load_roster()

        if agent not in data["agents"]:
            self._send_error_json(f"Agent '{agent}' not found", 404)
            return

        changes = []
        if "model" in body and body["model"]:
            data["agents"][agent]["model"] = body["model"]
            changes.append(f"model={body['model']}")
        if "context_window" in body and body["context_window"]:
            data["agents"][agent]["context_window"] = int(body["context_window"])
            changes.append(f"context={body['context_window']}")
        if "status" in body and body["status"] in ("online", "offline", "busy"):
            data["agents"][agent]["status"] = body["status"]
            changes.append(f"status={body['status']}")
        if "voice" in body and body["voice"]:
            data["agents"][agent]["voice"] = body["voice"]
            changes.append(f"voice={body['voice']}")
        if "cli_type" in body and body["cli_type"]:
            data["agents"][agent]["cli_type"] = body["cli_type"]
            changes.append(f"cli_type={body['cli_type']}")
        if "role" in body and body["role"]:
            new_role = body["role"]
            if new_role == "team-lead":
                for n, a in data["agents"].items():
                    if n != agent and a.get("role") == "team-lead":
                        a["role"] = "teammate" if a.get("cli_type") == "claude-code" else "independent"
                        changes.append(f"demoted {n} from team-lead")
            data["agents"][agent]["role"] = new_role
            changes.append(f"role={new_role}")

        roster_mod.save_roster(data)

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "agent_updated", f"{agent}: {', '.join(changes)}")

        self._send_json({"ok": True, "agent": agent, "changes": changes})

    # ── Action handlers ────────────────────────────────────────────

    def _handle_broadcast(self):
        """Broadcast a message to all online agents."""
        body = self._read_body()
        msg = body.get("message", "Broadcast from dashboard")
        bus = _get_module("message_bus")
        roster_mod = _get_module("roster")
        online = roster_mod.get_online()
        sent = 0
        for agent_name in online:
            if agent_name == "claude-lead":
                continue
            bus.send_message(
                from_agent="dashboard",
                to_agent=agent_name,
                msg_type="status",
                subject="Broadcast",
                body=msg,
            )
            sent += 1
        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "broadcast", f"Sent to {sent} agents: {msg[:80]}")
        self._send_json({"ok": True, "sent_to": sent, "message": msg})

    def _handle_action_status(self):
        """Speak the current status aloud."""
        body = self._read_body()
        roster_mod = _get_module("roster")
        online = roster_mod.get_online()
        total_ctx = sum(a["context_window"] for a in online.values())
        status_msg = f"{len(online)} agents online. {total_ctx:,} tokens of context."
        voice = _get_module("voice_router")
        voice.speak("claude-lead", status_msg)
        self._send_json({"ok": True, "status": status_msg})

    def _handle_shutdown_all(self):
        """Nuclear kill — ALL agents, listeners, companion, orphan audio."""
        import subprocess as _sp
        killall_script = PROTOCOL_ROOT / "bin" / "killall_agents.sh"
        try:
            _sp.run(["bash", str(killall_script)], timeout=15, capture_output=True)
        except Exception:
            pass
        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "shutdown_all", "Nuclear kill-all executed", level="warn")
        self._send_json({"ok": True, "message": "All agents killed"})

    # ── Session management ──────────────────────────────────────

    def _handle_sessions_list(self):
        """List all saved sessions."""
        sessions_dir = PROTOCOL_ROOT / "sessions"
        if not sessions_dir.exists():
            self._send_json([])
            return
        sessions = []
        for d in sorted(sessions_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            manifest = d / "manifest.json"
            if manifest.exists():
                try:
                    meta = json.loads(manifest.read_text())
                    meta["id"] = d.name
                    sessions.append(meta)
                except Exception:
                    sessions.append({"id": d.name, "name": d.name, "error": "bad manifest"})
        self._send_json(sessions)

    def _handle_session_save(self):
        """Save current state as a named session snapshot."""
        import shutil
        import datetime
        body = self._read_body()
        name = body.get("name", "").strip()
        if not name:
            name = datetime.datetime.now().strftime("session_%Y%m%d_%H%M%S")

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{ts}_{name.replace(' ', '_')}"
        session_dir = PROTOCOL_ROOT / "sessions" / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        # Copy state files
        for fname in ("roster.json", "taskboard.json", "activity_log.jsonl"):
            src = PROTOCOL_ROOT / fname
            if src.exists():
                shutil.copy2(str(src), str(session_dir / fname))

        # Copy inbox directory
        inbox_src = PROTOCOL_ROOT / "inbox"
        inbox_dst = session_dir / "inbox"
        if inbox_src.exists():
            shutil.copytree(str(inbox_src), str(inbox_dst))

        # Write manifest
        roster_mod = _get_module("roster")
        taskboard_mod = _get_module("taskboard")
        data = roster_mod.load_roster()
        agents_info = data.get("agents", {})
        online = sum(1 for a in agents_info.values() if a["status"] in ("online", "busy"))
        tasks = taskboard_mod.list_tasks()

        manifest = {
            "name": name,
            "timestamp": datetime.datetime.now().isoformat(),
            "agents_total": len(agents_info),
            "agents_online": online,
            "tasks_total": len(tasks),
            "tasks_by_status": {},
        }
        for t in tasks:
            s = t["status"]
            manifest["tasks_by_status"][s] = manifest["tasks_by_status"].get(s, 0) + 1

        (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "session_saved", f"Session '{name}' saved as {session_id}")

        self._send_json({"ok": True, "id": session_id, "name": name})

    def _handle_session_load(self):
        """Restore state from a saved session."""
        import shutil
        body = self._read_body()
        session_id = body.get("id", "").strip()
        if not session_id:
            self._send_error_json("Session ID required")
            return

        session_dir = PROTOCOL_ROOT / "sessions" / session_id
        if not session_dir.exists():
            self._send_error_json(f"Session '{session_id}' not found", 404)
            return

        # Restore state files
        for fname in ("roster.json", "taskboard.json", "activity_log.jsonl"):
            src = session_dir / fname
            if src.exists():
                shutil.copy2(str(src), str(PROTOCOL_ROOT / fname))

        # Restore inbox
        inbox_src = session_dir / "inbox"
        inbox_dst = PROTOCOL_ROOT / "inbox"
        if inbox_src.exists():
            # Clear existing inbox
            if inbox_dst.exists():
                shutil.rmtree(str(inbox_dst))
            shutil.copytree(str(inbox_src), str(inbox_dst))

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "session_loaded", f"Session '{session_id}' restored")

        self._send_json({"ok": True, "id": session_id, "restored": True})

    # ── ESCO + Task Delete handlers ─────────────────────────────

    def _handle_task_delete(self):
        """Delete a task by ID."""
        body = self._read_body()
        task_id = body.get("task_id")
        if not task_id:
            self._send_error_json("task_id required")
            return
        taskboard = _get_module("taskboard")
        try:
            result = taskboard.delete_task(int(task_id))
            activity_mod = _get_module("activity_log")
            activity_mod.log_activity("dashboard", "task_deleted", f"Task [{task_id}] deleted")
            self._send_json({"ok": True, **result})
        except ValueError as e:
            self._send_error_json(str(e))

    def _handle_esco_status(self):
        """Check ESCO companion loop process status."""
        vx_root = Path(__file__).resolve().parent.parent.parent / "VOXXXTEND"
        pid_files = [
            vx_root / "cache" / "handsfree.pid",
            Path("/tmp/voxxxtend_companion.pid"),
        ]
        alive = False
        pid = None
        for pf in pid_files:
            if pf.exists():
                try:
                    pid = int(pf.read_text().strip())
                    os.kill(pid, 0)
                    alive = True
                    break
                except (OSError, ValueError):
                    pid = None
        self._send_json({"active": alive, "pid": pid})

    def _handle_esco_toggle(self):
        """Launch or kill ESCO companion loop.

        Checks BOTH PID file locations:
        - cache/handsfree.pid (written by dashboard on launch)
        - /tmp/voxxxtend_companion.pid (written by companion itself)
        """
        import subprocess, signal as _signal
        vx_root = Path(__file__).resolve().parent.parent.parent / "VOXXXTEND"
        pid_files = [
            vx_root / "cache" / "handsfree.pid",
            Path("/tmp/voxxxtend_companion.pid"),
        ]

        # Find a live ESCO process from either PID file
        alive = False
        live_pid = None
        for pf in pid_files:
            if not pf.exists():
                continue
            try:
                pid = int(pf.read_text().strip())
                os.kill(pid, 0)  # Check if alive
                alive = True
                live_pid = pid
                break
            except (OSError, ValueError):
                try:
                    pf.unlink()
                except OSError:
                    pass

        if alive:
            # Kill the companion
            try:
                os.kill(live_pid, _signal.SIGTERM)
            except OSError:
                pass
            # Clean up ALL PID files
            for pf in pid_files:
                try:
                    pf.unlink()
                except OSError:
                    pass
            activity_mod = _get_module("activity_log")
            activity_mod.log_activity("dashboard", "esco_killed", f"ESCO stopped (pid {live_pid})")
            self._send_json({"ok": True, "action": "killed", "pid": live_pid})
        else:
            # Launch companion — do NOT write PID files here.
            # start_companion.py writes its own PID to /tmp/voxxxtend_companion.pid
            # via _acquire_pid_lock(). If we write first, it kills itself thinking
            # it's a stale instance.
            log_file = vx_root / "cache" / "handsfree.log"
            vx_python = str(vx_root / "venv" / "bin" / "python")
            proc = subprocess.Popen(
                [vx_python, str(vx_root / "bin" / "start_companion.py")],
                cwd=str(vx_root),
                env={**os.environ, "PYTHONPATH": str(vx_root)},
                stdout=open(str(log_file), "a"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            # Wait for companion to write its own PID file
            companion_pid = proc.pid
            for _ in range(10):
                time.sleep(0.5)
                for pf in pid_files:
                    if pf.exists():
                        try:
                            companion_pid = int(pf.read_text().strip())
                            break
                        except (OSError, ValueError):
                            pass
            activity_mod = _get_module("activity_log")
            activity_mod.log_activity("dashboard", "esco_launched", f"ESCO started (pid {companion_pid})")
            self._send_json({"ok": True, "action": "launched", "pid": companion_pid})

    # Track last ESCO transcription count for delta forwarding
    _esco_lock = threading.Lock()
    _esco_last_total = 0

    def _handle_esco_feed(self):
        """Proxy ESCO STT history from VOXXXTEND + auto-forward new transcriptions to claude-lead inbox."""
        import urllib.request as _urllib_req
        try:
            res = _urllib_req.urlopen("http://127.0.0.1:5050/stt/history?limit=10", timeout=2)
            data = json.loads(res.read())
        except Exception as e:
            self._send_json({"transcriptions": [], "total": 0, "error": str(e)})
            return

        # Auto-forward new transcriptions to claude-lead inbox (thread-safe)
        new_total = data.get("total", 0)
        transcriptions = data.get("transcriptions", [])
        with DashboardHandler._esco_lock:
            if new_total > DashboardHandler._esco_last_total and transcriptions:
                delta = new_total - DashboardHandler._esco_last_total
                new_items = transcriptions[-delta:] if delta <= len(transcriptions) else transcriptions
                bus = _get_module("message_bus")
                activity_mod = _get_module("activity_log")
                for item in new_items:
                    text = (item.get("text") or item.get("transcription") or "").strip()
                    if not text:
                        continue
                    try:
                        bus.send_message(
                            from_agent="esco",
                            to_agent="claude-lead",
                            msg_type="status",
                            subject="Voice command",
                            body=text,
                        )
                        activity_mod.log_activity("esco", "voice_forwarded", f"ESCO → claude-lead: {text[:80]}")
                    except Exception:
                        pass
                DashboardHandler._esco_last_total = new_total

        self._send_json(data)

    def _handle_upload(self):
        """Handle file upload via multipart form data (no cgi module — Python 3.13+)."""
        content_type = self.headers.get('Content-Type', '')
        if 'multipart/form-data' not in content_type:
            self._send_error_json("Multipart form data required")
            return

        # Parse boundary from Content-Type header
        boundary = None
        for part in content_type.split(';'):
            part = part.strip()
            if part.startswith('boundary='):
                boundary = part[len('boundary='):].strip().strip('"')
        if not boundary:
            self._send_error_json("Missing boundary in Content-Type")
            return

        # Read the full body
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length)
        boundary_bytes = boundary.encode()

        # Split by boundary, find the file part
        parts = body.split(b'--' + boundary_bytes)
        filename = None
        file_data = None
        for part in parts:
            if b'filename="' in part:
                # Extract filename
                header_end = part.find(b'\r\n\r\n')
                if header_end == -1:
                    continue
                header = part[:header_end].decode('utf-8', errors='replace')
                for line in header.split('\r\n'):
                    if 'filename="' in line:
                        start = line.index('filename="') + len('filename="')
                        end = line.index('"', start)
                        filename = line[start:end]
                file_data = part[header_end + 4:]
                # Strip trailing \r\n-- if present
                if file_data.endswith(b'\r\n'):
                    file_data = file_data[:-2]
                break

        if filename and file_data:
            upload_dir = PROTOCOL_ROOT / "uploads"
            upload_dir.mkdir(exist_ok=True)
            safe_name = filename.replace('/', '_').replace('\\', '_')
            dest = upload_dir / safe_name
            dest.write_bytes(file_data)
            activity_mod = _get_module("activity_log")
            activity_mod.log_activity("dashboard", "file_uploaded", f"Uploaded: {safe_name}")
            self._send_json({"ok": True, "path": str(dest), "name": safe_name})
        else:
            self._send_error_json("No file provided")

    # ── Clear handlers ──────────────────────────────────────────

    def _handle_clear_chat(self):
        """Clear all inbox messages across all agents (archives to .cleared/)."""
        import shutil
        inbox_root = PROTOCOL_ROOT / "inbox"
        cleared = 0
        if inbox_root.exists():
            for agent_dir in inbox_root.iterdir():
                if not agent_dir.is_dir():
                    continue
                for msg_file in list(agent_dir.glob("*.json")):
                    try:
                        msg_file.unlink()
                        cleared += 1
                    except OSError:
                        pass
                # Also remove .read markers
                for marker in list(agent_dir.glob("*.read")):
                    try:
                        marker.unlink()
                    except OSError:
                        pass

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "chat_cleared", f"Cleared {cleared} messages from all inboxes")
        self._send_json({"ok": True, "cleared": cleared})

    def _handle_clear_activity(self):
        """Truncate the activity log file."""
        log_file = PROTOCOL_ROOT / "activity_log.jsonl"
        try:
            # Truncate the file (keep it, just empty it)
            with open(log_file, "w") as f:
                f.truncate(0)
            self._send_json({"ok": True, "message": "Activity log cleared"})
        except OSError as e:
            self._send_error_json(f"Failed to clear activity log: {e}", 500)

    # ── Open / Prompts handlers ──────────────────────────────────

    def _handle_open(self):
        """Open a file in Finder or a URL in the browser via macOS 'open'."""
        import subprocess
        body = self._read_body()
        target = body.get("path", "").strip()
        if not target:
            self._send_error_json("path required")
            return
        expanded = os.path.expanduser(target)
        if target.startswith("http://") or target.startswith("https://"):
            subprocess.Popen(["open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif os.path.exists(expanded):
            subprocess.Popen(["open", "-R", expanded], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            self._send_error_json(f"Not found: {target}", 404)
            return
        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "file_opened", target[:80])
        self._send_json({"ok": True, "path": target})

    def _handle_prompts_list(self):
        """GET /api/prompts — return saved prompts from prompts.json."""
        prompts_file = PROTOCOL_ROOT / "prompts.json"
        if prompts_file.exists():
            self._send_json(json.loads(prompts_file.read_text()))
        else:
            self._send_json({"prompts": []})

    def _handle_prompts_save(self):
        """POST /api/prompts — write prompts to prompts.json."""
        body = self._read_body()
        prompts_file = PROTOCOL_ROOT / "prompts.json"
        prompts_file.write_text(json.dumps(body, indent=2))
        self._send_json({"ok": True})

    def _handle_bulk_deploy(self):
        """Bulk launch all offline agents with configured launchers."""
        roster_mod = _get_module("roster")
        launcher_mod = _get_module("cli_launcher")
        activity_mod = _get_module("activity_log")

        data = roster_mod.load_roster()
        agents = data.get("agents", {})

        launched = []
        failed = []

        for name, info in agents.items():
            if info.get("status") == "online" or info.get("role") == "team-lead":
                continue

            cli_type = info.get("cli_type", "")
            launcher_script = PROTOCOL_ROOT / "launchers" / f"launch_{cli_type}.sh"
            if not launcher_script.exists():
                continue

            result = launcher_mod.launch(cli_type, name, "Reporting for duty. Check inbox for tasks.")
            if "error" in result:
                failed.append({"agent": name, "reason": result["error"]})
                activity_mod.log_activity(name, "launch_failed", result["error"], level="error")
            else:
                launched.append(name)
                activity_mod.log_activity(name, "launched", f"Bulk deploy via dashboard")

        self._send_json({"ok": True, "launched": launched, "failed": failed})

    def _handle_listener_start(self):
        """Start auto-responder listener for an agent."""
        body = self._read_body()
        agent = body.get("agent")
        if not agent:
            self._send_error_json("agent required")
            return
        if not _validate_agent_name(agent):
            self._send_error_json("Invalid agent name (alphanumeric, hyphens, underscores only)")
            return

        listener_script = PROTOCOL_ROOT / "bin" / "agent_listener.py"
        if not listener_script.exists():
            self._send_error_json("agent_listener.py not found")
            return

        pid_file = PIDS_DIR / f"listener_{agent}.pid"
        if pid_file.exists():
            try:
                pid = int(pid_file.read_text().strip())
                os.kill(pid, 0)
                self._send_json({"ok": True, "status": "already_running", "pid": pid})
                return
            except (ValueError, ProcessLookupError):
                pid_file.unlink(missing_ok=True)

        import subprocess
        proc = subprocess.Popen(
            [sys.executable, str(listener_script), agent, "--daemon"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pid_file.write_text(str(proc.pid))

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity(agent, "listener_started", f"PID {proc.pid}")
        self._send_json({"ok": True, "status": "started", "pid": proc.pid})

    def _handle_listener_stop(self):
        """Stop auto-responder listener for an agent."""
        body = self._read_body()
        agent = body.get("agent")
        if not agent:
            self._send_error_json("agent required")
            return
        if not _validate_agent_name(agent):
            self._send_error_json("Invalid agent name (alphanumeric, hyphens, underscores only)")
            return

        pid_file = PIDS_DIR / f"listener_{agent}.pid"
        if not pid_file.exists():
            self._send_json({"ok": True, "status": "not_running"})
            return

        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, signal.SIGTERM)
            pid_file.unlink(missing_ok=True)

            activity_mod = _get_module("activity_log")
            activity_mod.log_activity(agent, "listener_stopped", f"PID {pid}")
            self._send_json({"ok": True, "status": "stopped"})
        except (ValueError, ProcessLookupError):
            pid_file.unlink(missing_ok=True)
            self._send_json({"ok": True, "status": "already_dead"})

    def _handle_agent_register(self):
        """Register a new agent into the roster."""
        body = self._read_body()
        name = body.get("name", "").strip()
        if not name:
            self._send_error_json("name required")
            return
        if not _validate_agent_name(name):
            self._send_error_json("Invalid agent name (alphanumeric, hyphens, underscores only)")
            return

        roster_mod = _get_module("roster")
        roster_mod.register(
            name=name,
            cli_type=body.get("cli_type", "unknown"),
            model=body.get("model", "unknown"),
            context_window=int(body.get("context_window", 200000)),
            voice=body.get("voice", "unassigned"),
            role=body.get("role", "independent"),
        )

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "agent_registered", f"Registered {name}")
        self._send_json({"ok": True, "agent": name})

    def _handle_agent_deregister(self):
        """Deregister an agent from the roster (offline agents only)."""
        body = self._read_body()
        name = body.get("name", "").strip()
        if not name:
            self._send_error_json("name required")
            return
        if not _validate_agent_name(name):
            self._send_error_json("Invalid agent name (alphanumeric, hyphens, underscores only)")
            return

        roster_mod = _get_module("roster")
        data = roster_mod.load_roster()
        agent = data.get("agents", {}).get(name)
        if not agent:
            self._send_error_json(f"Agent '{name}' not found")
            return
        if agent.get("status") == "online":
            self._send_error_json(f"Agent '{name}' is online — shut down first")
            return

        roster_mod.deregister(name)

        activity_mod = _get_module("activity_log")
        activity_mod.log_activity("dashboard", "agent_deregistered", f"Removed {name}")
        self._send_json({"ok": True, "agent": name})

    def _handle_listener_status(self):
        """Get listener status for all agents."""
        roster_mod = _get_module("roster")
        data = roster_mod.load_roster()

        statuses = {}
        for name in data.get("agents", {}):
            pid_file = PIDS_DIR / f"listener_{name}.pid"
            if pid_file.exists():
                try:
                    pid = int(pid_file.read_text().strip())
                    os.kill(pid, 0)
                    statuses[name] = "running"
                except (ValueError, ProcessLookupError):
                    statuses[name] = "stopped"
            else:
                statuses[name] = "stopped"

        self._send_json(statuses)

    # ── SSE (Server-Sent Events) ───────────────────────────────

    def _handle_sse(self):
        """Stream real-time events via Server-Sent Events.

        Watches activity_log.jsonl for new entries and roster/taskboard
        for mtime changes. Pushes categorized events to the client.
        Event types: activity, roster, task, chat
        """
        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        log_file = PROTOCOL_ROOT / "activity_log.jsonl"
        roster_file = PROTOCOL_ROOT / "roster.json"
        taskboard_file = PROTOCOL_ROOT / "taskboard.json"
        inbox_dir = PROTOCOL_ROOT / "inbox"

        # Initialize file positions and mtimes
        log_pos = log_file.stat().st_size if log_file.exists() else 0
        roster_mtime = roster_file.stat().st_mtime if roster_file.exists() else 0
        taskboard_mtime = taskboard_file.stat().st_mtime if taskboard_file.exists() else 0
        inbox_mtime = self._inbox_mtime(inbox_dir)

        # Carnal Code session tracking (G3)
        carnal_sessions_dir = Path.home() / ".carnal" / "sessions"
        _carnal_session_file = None   # Path of the session file currently tracked
        _carnal_session_mtime = 0     # mtime of that file when last read
        _carnal_msg_count = 0         # messages seen so far in that session

        # Send initial connection event
        self._sse_send("connected", {"status": "ok"})

        heartbeat_interval = 15
        poll_interval = 1.0
        last_heartbeat = time.time()

        try:
            while True:
                events_sent = False

                # Check activity log for new entries
                if log_file.exists():
                    current_size = log_file.stat().st_size
                    if current_size > log_pos:
                        with open(log_file, "r") as f:
                            f.seek(log_pos)
                            new_lines = f.readlines()
                            log_pos = f.tell()
                        for line in new_lines:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                entry = json.loads(line)
                                event_type = self._categorize_event(entry.get("action", ""))
                                self._sse_send(event_type, entry)
                                events_sent = True
                            except json.JSONDecodeError:
                                continue
                    elif current_size < log_pos:
                        # File was truncated/rotated
                        log_pos = 0

                # Check roster for changes
                if roster_file.exists():
                    mt = roster_file.stat().st_mtime
                    if mt > roster_mtime:
                        roster_mtime = mt
                        self._sse_send("roster", {"changed": True})
                        events_sent = True

                # Check taskboard for changes
                if taskboard_file.exists():
                    mt = taskboard_file.stat().st_mtime
                    if mt > taskboard_mtime:
                        taskboard_mtime = mt
                        self._sse_send("task", {"changed": True})
                        events_sent = True

                # Check inboxes for new messages
                if inbox_dir.exists():
                    mt = self._inbox_mtime(inbox_dir)
                    if mt > inbox_mtime:
                        inbox_mtime = mt
                        self._sse_send("chat", {"changed": True})
                        events_sent = True

                # Check Carnal Code sessions for new messages (G3)
                if carnal_sessions_dir.exists():
                    try:
                        # Find the newest session JSON file
                        session_files = sorted(
                            carnal_sessions_dir.glob("*.json"),
                            key=lambda p: p.stat().st_mtime,
                            reverse=True,
                        )
                        if session_files:
                            newest = session_files[0]
                            newest_mtime = newest.stat().st_mtime
                            # Switch to new session file if it changed
                            if newest != _carnal_session_file:
                                _carnal_session_file = newest
                                _carnal_session_mtime = 0
                                _carnal_msg_count = 0
                            # Read if mtime changed
                            if newest_mtime > _carnal_session_mtime:
                                _carnal_session_mtime = newest_mtime
                                with open(newest, "r", encoding="utf-8", errors="replace") as f:
                                    session_data = json.load(f)
                                messages = session_data.get("messages", [])
                                if len(messages) > _carnal_msg_count:
                                    new_msgs = messages[_carnal_msg_count:]
                                    _carnal_msg_count = len(messages)
                                    for msg in new_msgs:
                                        role = msg.get("role", "unknown")
                                        content = msg.get("content", "")
                                        if not content:
                                            continue
                                        self._sse_send("carnal_sync", {
                                            "role": role,
                                            "content": content[:2000],  # truncate to 2KB
                                            "session": newest.name,
                                            "timestamp": session_data.get("timestamp", ""),
                                        })
                                        events_sent = True
                    except (OSError, json.JSONDecodeError, KeyError):
                        pass  # Session file locked or malformed — skip silently

                # Heartbeat to keep connection alive
                now = time.time()
                if not events_sent and (now - last_heartbeat) >= heartbeat_interval:
                    self._sse_comment("heartbeat")
                    last_heartbeat = now

                time.sleep(poll_interval)

        except (BrokenPipeError, ConnectionResetError, OSError):
            # Client disconnected
            pass

    def _sse_send(self, event_type, data):
        """Send a single SSE event."""
        payload = json.dumps(data, default=str)
        msg = f"event: {event_type}\ndata: {payload}\n\n"
        self.wfile.write(msg.encode())
        self.wfile.flush()

    def _sse_comment(self, text):
        """Send an SSE comment (keepalive)."""
        self.wfile.write(f": {text}\n\n".encode())
        self.wfile.flush()

    @staticmethod
    def _categorize_event(action):
        """Map an activity action to an SSE event type."""
        if action in ("message_sent", "result_dropped"):
            return "chat"
        if action in ("agent_registered", "agent_deregistered", "status_changed"):
            return "roster"
        if action in ("task_created", "task_updated", "task_claimed"):
            return "task"
        return "activity"

    @staticmethod
    def _inbox_mtime(inbox_dir):
        """Get the most recent mtime across all inbox subdirectories."""
        latest = 0
        if not inbox_dir.exists():
            return latest
        for agent_dir in inbox_dir.iterdir():
            if not agent_dir.is_dir():
                continue
            for f in agent_dir.glob("*.json"):
                try:
                    mt = f.stat().st_mtime
                    if mt > latest:
                        latest = mt
                except OSError:
                    continue
        return latest

    # ── File browser ─────────────────────────────────────────────

    def _handle_files_list(self):
        _, params = self._parse_path()
        req_path = params.get("path", [str(PROTOCOL_ROOT)])[0]
        depth = int(params.get("depth", ["1"])[0])

        from file_browser import list_directory
        try:
            entries = list_directory(req_path, depth=depth)
            self._send_json({"ok": True, "entries": entries, "path": req_path})
        except ValueError as e:
            self._send_error_json(str(e))

    def _handle_files_read(self):
        _, params = self._parse_path()
        req_path = params.get("path", [""])[0]
        if not req_path:
            self._send_error_json("path required")
            return

        from file_browser import read_file
        try:
            result = read_file(req_path)
            self._send_json({"ok": True, **result})
        except ValueError as e:
            self._send_error_json(str(e))

    def _handle_git_diff(self):
        """Get git diff for a specific file."""
        _, params = self._parse_path()
        file_path = params.get("file", [""])[0]
        if not file_path:
            self._send_error_json("file parameter required")
            return

        # Validate file is within allowed roots
        from file_browser import _validate_path
        try:
            resolved = _validate_path(file_path)
        except ValueError as e:
            self._send_error_json(str(e))
            return

        # Find the git root for this file
        git_root = resolved.parent
        while git_root != git_root.parent:
            if (git_root / ".git").exists():
                break
            git_root = git_root.parent
        else:
            self._send_error_json("Not in a git repository")
            return

        # Get relative path from git root
        try:
            rel_path = str(resolved.relative_to(git_root))
        except ValueError:
            self._send_error_json("File not relative to git root")
            return

        import subprocess
        try:
            result = subprocess.run(
                ["git", "diff", "HEAD", "--", rel_path],
                cwd=str(git_root),
                capture_output=True, text=True, timeout=10,
            )
            diff_text = result.stdout
            additions = 0
            deletions = 0
            for line in diff_text.splitlines():
                if line.startswith('+') and not line.startswith('+++'):
                    additions += 1
                elif line.startswith('-') and not line.startswith('---'):
                    deletions += 1
            self._send_json({
                "ok": True,
                "diff_text": diff_text,
                "additions": max(0, additions),
                "deletions": max(0, deletions),
            })
        except subprocess.TimeoutExpired:
            self._send_error_json("Git diff timed out")
        except Exception as e:
            self._send_error_json(str(e))

    # ── Plan API handlers ─────────────────────────────────────────

    def _handle_plan_list(self):
        """List available plan documents."""
        _, params = self._parse_path()
        plan_dir = params.get("dir", [str(PROTOCOL_ROOT / "docs" / "superpowers" / "plans")])[0]

        from file_browser import _validate_path
        try:
            _validate_path(plan_dir)
        except ValueError:
            self._send_error_json("Directory not in allowed roots")
            return

        from plan_parser import list_plans
        plans = list_plans(plan_dir)
        self._send_json({"ok": True, "plans": plans, "directory": plan_dir})

    # ── TRACK E: Feed Proxy Endpoints ──────────────────
    _feed_cache = {}  # {url: (headlines, timestamp)}

    def _handle_feed_news(self):
        """Fetch AI news headlines from hardcoded RSS feeds. Cached 15 min."""
        import time
        import urllib.request
        import xml.etree.ElementTree as ET
        import re

        FEED_URLS = [
            'https://www.reddit.com/r/LocalLLaMA/.rss',
            'https://huggingface.co/blog/feed.xml',
        ]
        CACHE_TTL = 900  # 15 minutes
        now = time.time()

        all_headlines = []
        for url in FEED_URLS:
            cached = DashboardHandler._feed_cache.get(url)
            if cached and (now - cached[1]) < CACHE_TTL:
                all_headlines.extend(cached[0])
                continue
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'CARNALLSTARS3X/1.0'})
                with urllib.request.urlopen(req, timeout=3) as resp:
                    ct = resp.headers.get('Content-Type', '')
                    if 'xml' not in ct and 'rss' not in ct and 'atom' not in ct:
                        continue
                    data = resp.read(64000)  # limit read
                root = ET.fromstring(data)
                headlines = []
                # RSS 2.0: <item><title>
                for item in root.iter('item'):
                    title_el = item.find('title')
                    if title_el is not None and title_el.text:
                        clean = re.sub(r'<[^>]+>', '', title_el.text).strip()
                        if clean:
                            headlines.append(clean)
                # Atom: <entry><title>
                for ns in ['', '{http://www.w3.org/2005/Atom}']:
                    for entry in root.iter(f'{ns}entry'):
                        title_el = entry.find(f'{ns}title')
                        if title_el is not None and title_el.text:
                            clean = re.sub(r'<[^>]+>', '', title_el.text).strip()
                            if clean:
                                headlines.append(clean)
                headlines = headlines[:10]
                DashboardHandler._feed_cache[url] = (headlines, now)
                all_headlines.extend(headlines)
            except Exception:
                # Use cached on failure
                cached = DashboardHandler._feed_cache.get(url)
                if cached:
                    all_headlines.extend(cached[0])

        self._send_json({"headlines": all_headlines[:10]})

    def _handle_feed_models(self):
        """Query local Ollama for installed models."""
        import urllib.request
        try:
            req = urllib.request.Request('http://localhost:11434/api/tags', headers={'Accept': 'application/json'})
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
            models = []
            for m in data.get('models', []):
                models.append({
                    'name': m.get('name', ''),
                    'size': m.get('size', 0),
                    'modified': m.get('modified_at', '')
                })
            self._send_json({"installed": models, "count": len(models)})
        except Exception:
            self._send_json({"installed": [], "count": 0})

    # ── TRACK B4: File Move ──────────────────────────────
    def _handle_files_move(self):
        """Move a file or directory within allowed roots."""
        body = self._read_body()
        src = body.get("src", "")
        dst = body.get("dst", "")
        if not src or not dst:
            self._send_error_json("src and dst required")
            return
        from file_browser import move_file
        try:
            result = move_file(src, dst)
            self._send_json(result)
        except ValueError as e:
            self._send_error_json(str(e), 400)

    # ── TRACK B5L1: Open in External Terminal ────────────
    def _handle_terminal_open(self):
        """Open a path in iTerm2 or Terminal.app."""
        import shlex
        import subprocess as sp
        body = self._read_body()
        target = body.get("path", "")
        if not target:
            self._send_error_json("path required")
            return
        from file_browser import _validate_path
        try:
            resolved = _validate_path(target)
        except ValueError:
            self._send_error_json("Path not in allowed roots", 400)
            return
        # Use the directory containing the file if it's a file
        dir_path = str(resolved) if resolved.is_dir() else str(resolved.parent)
        safe_path = shlex.quote(dir_path)
        # Try iTerm2 first, fall back to Terminal.app
        try:
            sp.Popen(['osascript', '-e',
                f'tell application "iTerm2" to create window with default profile command "cd {safe_path} && exec $SHELL"'],
                stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            self._send_json({"status": "ok", "app": "iTerm2", "path": dir_path})
        except Exception:
            try:
                sp.Popen(['open', '-a', 'Terminal', dir_path],
                    stdout=sp.DEVNULL, stderr=sp.DEVNULL)
                self._send_json({"status": "ok", "app": "Terminal", "path": dir_path})
            except Exception as e:
                self._send_error_json(f"Failed to open terminal: {e}", 500)

    # ── TRACK G1: PTY Endpoints ──────────────────────────
    def _handle_pty_start(self):
        """Start a new PTY session with Carnal Code."""
        body = self._read_body()
        provider = body.get("provider", "ollama")
        model = body.get("model", "llama3.2:latest")
        cols = body.get("cols", 80)
        rows = body.get("rows", 24)
        try:
            pid = _pty_manager.start(provider=provider, model=model, cols=cols, rows=rows)
            self._send_json({"status": "ok", "pid": pid})
        except RuntimeError as e:
            self._send_error_json(str(e), 409)
        except FileNotFoundError as e:
            self._send_error_json(str(e), 404)

    def _handle_pty_input(self):
        """Send keystrokes to the PTY."""
        import base64
        body = self._read_body()
        data_b64 = body.get("data", "")
        if not data_b64:
            self._send_error_json("data required")
            return
        if not _pty_manager.is_alive():
            self._send_error_json("no_session", 404)
            return
        try:
            _pty_manager.write(base64.b64decode(data_b64))
            self._send_json({"status": "ok"})
        except Exception as e:
            self._send_error_json(str(e), 500)

    def _handle_pty_resize(self):
        """Resize the PTY window."""
        body = self._read_body()
        cols = body.get("cols", 80)
        rows = body.get("rows", 24)
        if not _pty_manager.is_alive():
            self._send_error_json("no_session", 404)
            return
        _pty_manager.resize(cols, rows)
        self._send_json({"status": "ok"})

    def _handle_pty_kill(self):
        """Kill the active PTY session."""
        if not _pty_manager.is_alive() and not _pty_manager.pid:
            self._send_error_json("no_session", 404)
            return
        _pty_manager.kill()
        self._send_json({"status": "ok"})

    def _handle_pty_output(self):
        """SSE stream of PTY output. Sends base64-encoded chunks."""
        import base64
        import time

        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            while True:
                if not _pty_manager.is_alive() and not _pty_manager.output_buffer:
                    self.wfile.write(b"event: carnal_pty_ended\ndata: {}\n\n")
                    self.wfile.flush()
                    break
                chunks = _pty_manager.drain()
                for chunk in chunks:
                    if chunk == b"__PTY_EOF__":
                        self.wfile.write(b"event: carnal_pty_ended\ndata: {}\n\n")
                        self.wfile.flush()
                        return
                    encoded = base64.b64encode(chunk).decode()
                    self.wfile.write(f"data: {encoded}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Client disconnected

    def _handle_plan_load(self):
        """Parse a plan and create taskboard entries."""
        body = self._read_body()
        path = body.get("path", "")
        if not path:
            self._send_error_json("path required")
            return

        plan_path = Path(path)
        if not plan_path.exists():
            self._send_error_json(f"Plan file not found: {path}")
            return
        if plan_path.suffix != ".md":
            self._send_error_json("Plan must be a .md file")
            return

        from plan_parser import parse_plan_file
        from file_browser import add_allowed_root

        try:
            parsed = parse_plan_file(path)
        except Exception as e:
            self._send_error_json(f"Failed to parse plan: {e}")
            return

        if parsed.get("error"):
            self._send_error_json(parsed["error"])
            return

        # Validate plan is within an existing allowed root or ~/CODE/
        plan_dir = str(Path(path).parent)
        plan_dir_resolved = str(Path(plan_dir).resolve())
        from file_browser import _validate_path
        try:
            _validate_path(plan_dir)
        except ValueError:
            # Not in existing roots — check if within ~/CODE/ (cross-project plans)
            code_root = str(Path.home() / "CODE")
            if not plan_dir_resolved.startswith(code_root):
                self._send_error_json(f"Plan path outside allowed directories")
                return
        add_allowed_root(plan_dir)

        # Create taskboard entries
        taskboard = _get_module("taskboard")
        activity_mod = _get_module("activity_log")
        task_ids = []

        for t in parsed["tasks"]:
            task = taskboard.create_task(
                title=f"Task {t['task_number']}: {t['title']}",
                description=f"From plan: {parsed['title']}",
                priority="high",
                subtasks=t["steps"],
                plan_ref=path,
            )
            task_ids.append(task["task_id"])

        activity_mod.log_activity(
            "dashboard", "plan_loaded",
            f"Plan '{parsed['title']}' loaded — {len(task_ids)} tasks created"
        )

        self._send_json({
            "ok": True,
            "task_ids": task_ids,
            "plan": {
                "title": parsed["title"],
                "goal": parsed["goal"],
                "task_count": len(parsed["tasks"]),
            }
        })

    def _handle_plan_deploy(self):
        """Deploy agents for plan tasks."""
        body = self._read_body()
        task_ids = body.get("task_ids", [])
        assignments = body.get("agent_assignments", {})

        if not task_ids:
            self._send_error_json("task_ids required")
            return

        taskboard_mod = _get_module("taskboard")
        roster_mod = _get_module("roster")
        launcher_mod = _get_module("cli_launcher")
        bus_mod = _get_module("message_bus")
        activity_mod = _get_module("activity_log")

        # Get online agents (excluding lead)
        roster_data = roster_mod.load_roster()
        available = [
            name for name, info in roster_data.get("agents", {}).items()
            if info.get("status") == "online" and info.get("role") != "team-lead"
        ]

        deployed = []
        failed = []

        for i, tid in enumerate(task_ids):
            agent = assignments.get(str(tid))
            if not agent and available:
                agent = available[i % len(available)]

            if not agent:
                failed.append({"task_id": tid, "reason": "No available agents"})
                continue

            try:
                task = taskboard_mod.update_task(int(tid), owner=agent, status="in_progress")
            except ValueError as e:
                failed.append({"task_id": tid, "reason": str(e)})
                continue

            agent_info = roster_data.get("agents", {}).get(agent, {})
            cli_type = agent_info.get("cli_type", "claude-code")

            bus_mod.send_message(
                from_agent="claude-lead",
                to_agent=agent,
                msg_type="task",
                subject=task["title"],
                body=f"Execute this task from the plan.\n\nPlan: {task.get('plan_ref', '')}\n\nSteps:\n" +
                     "\n".join(f"- [ ] {s['description']}" for s in task.get("subtasks", [])),
            )

            launcher_script = PROTOCOL_ROOT / "launchers" / f"launch_{cli_type}.sh"
            if launcher_script.exists():
                result = launcher_mod.launch(cli_type, agent, task["title"])
                if "error" not in result:
                    deployed.append({"task_id": tid, "agent": agent, "status": "launched"})
                    activity_mod.log_activity(agent, "deployed_for_task", f"Task [{tid}]: {task['title']}")
                else:
                    deployed.append({"task_id": tid, "agent": agent, "status": "inbox_only"})
            else:
                deployed.append({"task_id": tid, "agent": agent, "status": "inbox_only"})

        self._send_json({"ok": True, "deployed": deployed, "failed": failed})

    def _handle_task_progress(self):
        """Update a subtask step's completion status."""
        body = self._read_body()
        task_id = body.get("task_id")
        step_index = body.get("step_index")
        checked = body.get("checked", True)

        if task_id is None or step_index is None:
            self._send_error_json("task_id and step_index required")
            return

        taskboard = _get_module("taskboard")
        try:
            task = taskboard.update_subtask(int(task_id), int(step_index), bool(checked))
            self._send_json({"ok": True, "task": task})
        except ValueError as e:
            self._send_error_json(str(e))

    def _handle_task_review(self):
        """Review a completed task — approve, reject, or request changes."""
        body = self._read_body()
        task_id = body.get("task_id")
        action = body.get("action")
        feedback = body.get("feedback", "")

        if not task_id or not action:
            self._send_error_json("task_id and action required")
            return

        taskboard_mod = _get_module("taskboard")
        bus_mod = _get_module("message_bus")
        activity_mod = _get_module("activity_log")

        try:
            task = None
            with taskboard_mod.locked_taskboard(readonly=True) as (data, _):
                for t in data["tasks"]:
                    if t["task_id"] == int(task_id):
                        task = t
                        break

            if not task:
                self._send_error_json(f"Task {task_id} not found")
                return

            agent = task.get("owner", "")

            if action == "reject":
                taskboard_mod.update_task(int(task_id), status="pending")
                if agent:
                    bus_mod.send_message("claude-lead", agent, "feedback",
                        f"Task [{task_id}] REJECTED", feedback or "Please redo this task.")
            elif action == "request_changes":
                taskboard_mod.update_task(int(task_id), status="in_progress")
                if agent:
                    bus_mod.send_message("claude-lead", agent, "feedback",
                        f"Task [{task_id}] needs changes", feedback or "Please address the feedback.")
            elif action == "approve":
                if agent:
                    bus_mod.send_message("claude-lead", agent, "feedback",
                        f"Task [{task_id}] APPROVED", feedback or "Good work.")

            activity_mod.log_activity("claude-lead", f"task_{action}",
                f"Task [{task_id}]: {task['title']} — {action}")

            self._send_json({"ok": True, "action": action, "task_id": task_id})
        except ValueError as e:
            self._send_error_json(str(e))

    # ── Logging ──────────────────────────────────────────────────

    def log_message(self, format, *args):
        """Override to prefix with timestamp."""
        ts = __import__("datetime").datetime.now().strftime("%H:%M:%S")
        sys.stderr.write(f"[{ts}] {self.address_string()} {format % args}\n")


class ThreadedDashboardServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP server — required for SSE (long-lived connections)."""
    daemon_threads = True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ALLSTAR Dashboard Server")
    parser.add_argument("--port", type=int, default=7777, help="Port (default: 7777)")
    parser.add_argument("--bind", default="127.0.0.1", help="Bind address (default: 0.0.0.0)")
    args = parser.parse_args()

    from file_browser import set_allowed_roots
    set_allowed_roots([str(PROTOCOL_ROOT)])

    server = ThreadedDashboardServer((args.bind, args.port), DashboardHandler)
    print(f"ALLSTAR Dashboard running on http://{args.bind}:{args.port}")
    print(f"SSE endpoint: http://{args.bind}:{args.port}/api/events")
    print(f"Press Ctrl+C to stop")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
        server.shutdown()


if __name__ == "__main__":
    main()
