"""Shared fixtures. No test reaches the network or a real LLM."""

from __future__ import annotations

import socket
from datetime import UTC, datetime

import pytest

from ragprobe.models import TestItem
from ragprobe.storage import (
    ResultRecord,
    RunData,
    RunInfo,
    RunStatus,
    ScoreRecord,
    Storage,
)


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    """Keep the user's database and API key out of the tests."""
    monkeypatch.setenv("RAGPROBE_HOME", str(tmp_path / "home"))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def storage(tmp_path):
    instance = Storage(tmp_path / "home")
    yield instance
    instance.close()


@pytest.fixture
def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def make_item():
    def build(**overrides):
        values = {
            "id": "q1",
            "question": "What is the fee?",
            "reference_answer": "60 shekels",
            "reference_sources": [{"source": "guide.pdf", "page": 2}],
            "language": "en",
            "tags": ["numeric"],
        }
        return TestItem.model_validate({**values, **overrides})

    return build


@pytest.fixture
def make_result():
    def build(question_id="q1", scores=None, **overrides):
        values = {
            "question_id": question_id,
            "question": "What is the fee?",
            "reference_answer": "60 shekels",
            "reference_sources": [{"source": "guide.pdf", "page": 2}],
            "language": "en",
            "tags": ["numeric"],
            "review_status": "reviewed",
            "status": "ok",
            "answer": "It is 60 shekels.",
            "latency_ms": 100.0,
            "scores": [ScoreRecord(metric=m, value=v) for m, v in (scores or {}).items()],
        }
        return ResultRecord.model_validate({**values, **overrides})

    return build


@pytest.fixture
def make_run():
    def build(run_id="run-a", results=(), **overrides):
        values = {
            "id": run_id,
            "target_name": "demo",
            "status": RunStatus.COMPLETED,
            "started_at": datetime(2026, 1, 1, tzinfo=UTC),
            "testset_path": "testset.jsonl",
            "testset_hash": "hash",
            "config_snapshot": {"name": "demo", "metadata": {"chunk_size": 300}},
            "ragprobe_version": "0.1.0",
        }
        return RunData(run=RunInfo.model_validate({**values, **overrides}), results=list(results))

    return build
