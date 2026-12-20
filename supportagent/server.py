"""Small web server for the chat UI. Standard library only (no extra installs).

    python -m supportagent.server                 # extractive baseline, http://127.0.0.1:8000
    python -m supportagent.server --mode gemini   # real LLM (needs GEMINI_API_KEY in .env)

Endpoints: GET /api/info, POST /api/chat, POST /api/reset, GET /api/source?id=<chunk id>
Each browser session gets its own agent, so cancellations and chat history are not shared.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import OrderedDict
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import config
from .chunking import load_chunks
from .factory import build_agent

WEB_DIR = config.ROOT / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
MAX_BODY = 8 * 1024
MAX_SESSIONS = 200
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
CHUNK_RE = re.compile(r"^[a-z_]+#\d+$")

DEMO_ORDERS = {  # order id -> what it is good for trying
    "KG100204": "Shipped, arrives soon",
    "KG100205": "Processing, can be cancelled",
    "KG100201": "Delivered electronics, still returnable",
    "KG100203": "Delivered, mixed return windows",
    "KG100208": "Final-sale item",
}
EXAMPLES = ["How long do I have to return shoes?", "Is cash on delivery available for a ₹15,000 order?",
            "Which cities get express delivery?", "My parcel is late. What can I do?"]


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class SupportApp:
    def __init__(self, mode: str = "extractive", tickets_path=None, agent_factory=None):
        self.mode, self.tickets_path, self.agent_factory = mode, tickets_path, agent_factory  # factory: for tests
        self.sessions: OrderedDict[str, tuple] = OrderedDict()  # id -> (agent, lock)
        self.lock = threading.Lock()
        self.chunks = {c.id: c for c in load_chunks(config.DOCS_DIR, config.CHUNKING)}
        orders = {o["order_id"]: o for o in json.loads(config.ORDERS_PATH.read_text(encoding="utf-8"))}
        self.demo_orders = [{"order_id": i, "phone_last4": orders[i]["phone_last4"], "note": n}
                            for i, n in DEMO_ORDERS.items() if i in orders]

    def _session(self, sid: str):
        if not SESSION_RE.match(sid or ""):
            raise ApiError(400, "Invalid session id.")
        with self.lock:
            if sid not in self.sessions:
                if len(self.sessions) >= MAX_SESSIONS:
                    self.sessions.popitem(last=False)
                agent = self.agent_factory() if self.agent_factory else build_agent(self.mode, tickets_path=self.tickets_path)
                self.sessions[sid] = (agent, threading.Lock())
            self.sessions.move_to_end(sid)
            return self.sessions[sid]

    def info(self) -> dict:
        model = config.GEMINI_MODEL if self.mode == "gemini" else None
        return {"mode": self.mode, "model": model, "examples": EXAMPLES, "demo_orders": self.demo_orders,
                "threshold": config.CONFIDENCE_THRESHOLD}

    def chat(self, sid: str, message) -> dict:
        if not isinstance(message, str):
            raise ApiError(400, "Field 'message' must be text.")
        agent, lock = self._session(sid)
        with lock:
            res = agent.respond(message)
        out = asdict(res)
        out["threshold"] = agent.threshold
        out["sources"] = [{"id": c, "title": self.chunks[c].text.split(" - ")[0] if self.chunks[c].heading else "", "heading": self.chunks[c].heading}
                          for c in res.citations if c in self.chunks]
        return out

    def reset(self, sid: str) -> dict:
        if not SESSION_RE.match(sid or ""):
            raise ApiError(400, "Invalid session id.")
        with self.lock:
            self.sessions.pop(sid, None)
        return {"ok": True}

    def source(self, cid: str) -> dict:
        c = self.chunks.get(cid) if CHUNK_RE.match(cid or "") else None
        if not c:
            raise ApiError(404, "Source not found.")
        text, title = c.text, ""
        first, _, rest = text.partition("\n")
        if c.heading and first.endswith(" - " + c.heading):  # chunk text starts with "Doc title - Section"
            title, text = first[: -len(c.heading) - 3], rest
        return {"id": c.id, "doc": c.doc, "title": title, "heading": c.heading, "text": text.strip()}


def make_handler(app: SupportApp, verbose: bool = False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "KestrelSupport"

        def log_message(self, fmt, *args):
            if verbose:
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _send(self, status: int, body: bytes, ctype: str, api: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            if api:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj):
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", api=True)

        def _read_json(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ApiError(400, "Bad Content-Length.")
            if n <= 0 or n > MAX_BODY:
                raise ApiError(413 if n > MAX_BODY else 400, "Request body missing or too large.")
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise ApiError(400, "Body must be valid JSON.")
            if not isinstance(data, dict):
                raise ApiError(400, "Body must be a JSON object.")
            return data

        def _guard(self, fn):
            try:
                fn()
            except ApiError as e:
                self._json(e.status, {"error": e.message})
            except Exception as e:  # never leak internals to the browser
                sys.stderr.write(f"server error: {type(e).__name__}: {e}\n")
                self._json(500, {"error": "Something went wrong on the server."})

        def do_GET(self):
            def go():
                url = urlparse(self.path)
                if url.path in STATIC:
                    name, ctype = STATIC[url.path]
                    f = WEB_DIR / name
                    if not f.exists():
                        raise ApiError(404, "Not found.")
                    return self._send(200, f.read_bytes(), ctype)
                if url.path == "/api/info":
                    return self._json(200, app.info())
                if url.path == "/api/source":
                    return self._json(200, app.source(parse_qs(url.query).get("id", [""])[0]))
                raise ApiError(404, "Not found.")
            self._guard(go)

        def do_POST(self):
            def go():
                url = urlparse(self.path)
                if url.path == "/api/chat":
                    d = self._read_json()
                    return self._json(200, app.chat(d.get("session_id", ""), d.get("message")))
                if url.path == "/api/reset":
                    return self._json(200, app.reset(self._read_json().get("session_id", "")))
                raise ApiError(404, "Not found.")
            self._guard(go)

    return Handler


def make_server(app: SupportApp, host: str = "127.0.0.1", port: int = 8000, verbose: bool = False) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app, verbose))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["extractive", "gemini"], default="extractive")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    if a.mode == "gemini":
        build_agent("gemini")  # fail fast with a clear message if the key or SDK is missing
    srv = make_server(SupportApp(a.mode), a.host, a.port, verbose=True)
    print(f"Kestrel Goods support ({a.mode}) at http://{a.host}:{a.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
