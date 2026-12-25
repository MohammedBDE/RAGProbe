"""The SupportHub bridge against a stand-in backend."""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture
def bridges(project_root, monkeypatch):
    monkeypatch.syspath_prepend(str(project_root / "examples" / "bridges"))
    import bridge_server
    import supporthub

    yield bridge_server, supporthub
    for name in ("bridge_server", "supporthub"):
        sys.modules.pop(name)


@pytest.fixture
def start():
    servers = []

    def run(handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield run
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def backend(start):
    """Imitates the SupportHub endpoints and records the calls."""
    calls = []

    class Backend(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(("GET", self.path.split("?")[0]))
            if self.path != "/health" and self.headers["Authorization"] != "Bearer t":
                self.reply(401, {})
                return
            self.reply(200, {"articles": [{"title": f"A{i}", "content": "text"} for i in range(5)]})

        def do_POST(self):
            calls.append(("POST", self.path))
            self.rfile.read(int(self.headers["Content-Length"]))
            replies = {
                "/auth/login": {"token": "t"},
                "/tickets": {"ticket": {"id": 7}},
                "/tickets/7/suggest-reply": {"suggestion": "Dear customer"},
            }
            self.reply(200, replies[self.path])

        def reply(self, status, payload):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *args):
            pass

    return start(Backend), calls


def test_question_becomes_a_ticket_and_its_reply_the_answer(bridges, backend):
    url, calls = backend
    _, supporthub = bridges
    hub = supporthub.SupportHub(url, "e", "p")
    result = supporthub.answer(hub, "Why?", retrieval_only=False)
    assert result["answer"] == "Dear customer"
    assert [context["source"] for context in result["contexts"]] == ["A0", "A1", "A2"]
    assert ("POST", "/tickets") in calls


def test_retrieval_only_creates_no_ticket(bridges, backend):
    url, calls = backend
    _, supporthub = bridges
    result = supporthub.answer(supporthub.SupportHub(url, "e", "p"), "Why?", retrieval_only=True)
    assert result["answer"] == ""
    assert ("POST", "/tickets") not in calls


def test_remote_instances_are_refused(bridges):
    _, supporthub = bridges
    for url in ("https://support.example.com", "http://localhost.example.com"):
        with pytest.raises(SystemExit, match="Refusing"):
            supporthub.SupportHub(url, "e", "p")


def test_bridge_reports_failures_and_health(bridges, start):
    bridge_server, _ = bridges

    def broken(question):
        raise RuntimeError("index missing")

    url = start(bridge_server.make_handler(broken, lambda: False))
    request = urllib.request.Request(f"{url}/ask", b'{"question": "q"}')
    with pytest.raises(urllib.error.HTTPError) as failure:
        urllib.request.urlopen(request)
    assert failure.value.code == 500
    assert b"index missing" in failure.value.read()
    with pytest.raises(urllib.error.HTTPError) as unhealthy:
        urllib.request.urlopen(f"{url}/health")
    assert unhealthy.value.code == 503
