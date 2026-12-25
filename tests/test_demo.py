import io
import json
import sys

import pytest
from fastapi.testclient import TestClient

from ragprobe.adapters import parse_response
from ragprobe.demo import __main__ as demo_main
from ragprobe.demo.app import app
from ragprobe.demo.engine import DOCS_DIR, ask


@pytest.mark.parametrize(
    ("question", "source", "page"),
    [
        ("How long is the loan period?", "library_en.txt", 2),
        ("متى افتُتح المتحف؟", "museum_ar.txt", 1),
        ("באיזו שעה נסגר הגן ביום שישי?", "garden_he.txt", 1),
    ],
)
def test_answers_cite_the_page_they_come_from(question, source, page):
    response = parse_response(ask(question))
    citation = response.citations[0]
    assert (citation.source, citation.page) == (source, page)
    text = (DOCS_DIR / source).read_text(encoding="utf-8").split("\f")[page - 1]
    assert citation.quote in " ".join(text.split())


def test_declines_when_nothing_matches():
    response = parse_response(ask("Quantum chromodynamics?"))
    assert response.citations == []
    assert "could not find" in response.answer


def test_http_interface():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/ask", json={"question": "How long is the loan period?"}).json()["answer"]


def test_stdin_interface(monkeypatch):
    stdin = io.TextIOWrapper(io.BytesIO("متى افتُتح المتحف؟".encode()), encoding="utf-8")
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["demo", "--stdin"])
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    demo_main.main()
    assert "1994" in json.loads(stdout.buffer.getvalue().decode("utf-8"))["answer"]
