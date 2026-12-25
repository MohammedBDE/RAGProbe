"""HTTP bridge for SupportHub, a ticket system without a question endpoint.

SupportHub answers tickets, not questions. For each question this bridge opens a ticket and
asks for a suggested reply, so it writes to the database: point it at a test instance. It
refuses to talk to anything but localhost.

    python examples/bridges/supporthub.py --port 8771 [--retrieval-only]

With ``--retrieval-only`` it only searches the knowledge base and writes nothing.
Settings come from SUPPORTHUB_URL, SUPPORTHUB_EMAIL and SUPPORTHUB_PASSWORD.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from bridge_server import serve

# Same number of articles SupportHub gives its model (knowledgeSearch.js).
ARTICLES_USED = 3
MAX_SUBJECT = 200


class SupportHub:
    """A minimal client for the endpoints needed to answer a question."""

    def __init__(self, url: str, email: str, password: str, timeout: float = 120) -> None:
        if urllib.parse.urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise SystemExit(f"Refusing to create test tickets on {url}: use a local instance.")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._credentials = {"email": email, "password": password}
        self._token: str | None = None

    def healthy(self) -> bool:
        """Tell whether the backend and its database are up."""
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=3) as response:
                return response.status == 200
        except OSError:
            return False

    def search(self, text: str) -> list[dict[str, Any]]:
        """Run the search SupportHub itself uses, keeping as many articles as it does."""
        query = urllib.parse.urlencode({"search": text})
        articles = self._call("GET", f"/knowledge-base?{query}")["articles"]
        return articles[:ARTICLES_USED]

    def suggest_reply(self, subject: str, body: str) -> str:
        """Open a ticket and return the drafted reply."""
        ticket = {"customerName": "RAGProbe", "subject": subject, "body": body}
        created = self._call("POST", "/tickets", ticket)
        ticket_id = created["ticket"]["id"]
        return self._call("POST", f"/tickets/{ticket_id}/suggest-reply", {})["suggestion"]

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        if self._token is None:
            self._token = self._request("POST", "/auth/login", self._credentials)["token"]
        try:
            return self._request(method, path, payload)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 401:
                self._token = None  # expired: log in again on the next call
            raise RuntimeError(f"{method} {path.split('?')[0]}: HTTP {exc.code} {detail}") from exc

    def _request(self, method: str, path: str, payload: dict[str, Any] | None) -> Any:
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.url + path, data, headers, method=method)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)


def answer(hub: SupportHub, question: str, retrieval_only: bool) -> dict[str, Any]:
    """Answer in the RAGProbe format. Articles have no pages, so their title is the source."""
    subject = question[:MAX_SUBJECT]
    articles = hub.search(f"{subject} {question}")  # what suggest-reply searches for
    return {
        "answer": "" if retrieval_only else hub.suggest_reply(subject, question),
        "contexts": [
            {"text": f"{article['title']}\n\n{article['content']}", "source": article["title"]}
            for article in articles
        ],
        "citations": [],
    }


def main() -> None:
    """Parse arguments and serve on localhost."""
    parser = argparse.ArgumentParser(description="HTTP bridge for SupportHub")
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="search only, without creating tickets"
    )
    args = parser.parse_args()
    missing = [n for n in ("SUPPORTHUB_EMAIL", "SUPPORTHUB_PASSWORD") if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"Set {' and '.join(missing)}")
    hub = SupportHub(
        os.environ.get("SUPPORTHUB_URL", "http://localhost:3000"),
        os.environ["SUPPORTHUB_EMAIL"],
        os.environ["SUPPORTHUB_PASSWORD"],
    )
    serve(lambda q: answer(hub, q, args.retrieval_only), args.port, hub.healthy)


if __name__ == "__main__":
    main()
