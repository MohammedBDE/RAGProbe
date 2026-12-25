"""The HTTP side shared by the bridges. Standard library only, so any Python can run it."""

from __future__ import annotations

import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Ask = Callable[[str], dict[str, Any]]


def make_handler(ask: Ask, healthy: Callable[[], bool]) -> type[BaseHTTPRequestHandler]:
    """Create the request handler for ``GET /health`` and ``POST /ask``."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                self._reply(404, {"error": "unknown path"})
            elif healthy():
                self._reply(200, {"status": "ok"})
            else:
                self._reply(503, {"status": "the application is not reachable"})

        def do_POST(self) -> None:
            if self.path != "/ask":
                self._reply(404, {"error": "unknown path"})
                return
            try:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                question = json.loads(body)["question"]
            except (ValueError, KeyError, TypeError):
                self._reply(400, {"error": 'expected {"question": "..."}'})
                return
            try:
                self._reply(200, ask(question))
            except Exception as exc:  # report any failure of the application to RAGProbe
                self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _reply(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve(ask: Ask, port: int, healthy: Callable[[], bool] = lambda: True) -> None:
    """Serve on localhost until the process is stopped."""
    ThreadingHTTPServer(("127.0.0.1", port), make_handler(ask, healthy)).serve_forever()
