import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from ragprobe.errors import StorageError
from ragprobe.storage import MetricStatus, RunStatus, ScoreRecord, Storage


def test_run_round_trip(storage, make_run, make_result):
    result = make_result(
        contexts=[{"text": "نص", "source": "a.pdf", "page": 1}], raw_output={"answer": "x"}
    )
    storage.create_run(make_run().run)
    storage.add_result("run-a", result)
    score = ScoreRecord(
        metric="mrr", value=None, status=MetricStatus.NOT_APPLICABLE, details={"a": [1]}
    )
    storage.add_scores("run-a", "q1", [score])
    storage.finish_run("run-a", RunStatus.COMPLETED)

    loaded = storage.load_run("run-a")
    assert loaded.run.finished_at.tzinfo is not None
    assert loaded.run.started_at == make_run().run.started_at
    assert loaded.results == [result.model_copy(update={"scores": [score]})]


def test_runs_are_found_by_unambiguous_prefix(storage, make_run):
    storage.create_run(make_run("run-a1").run)
    storage.create_run(make_run("run-b1").run)
    assert storage.load_run("run-a").run.id == "run-a1"
    with pytest.raises(StorageError, match="several"):
        storage.load_run("run-")
    for missing in ("nope", "", "run%"):
        with pytest.raises(StorageError, match="not found"):
            storage.load_run(missing)


def test_cache_keeps_the_first_reply(storage):
    assert storage.get_cached_reply("k") is None
    storage.cache_reply("k", {"score": 1}, 10, 5)
    storage.cache_reply("k", {"score": 0}, 1, 1)
    assert storage.get_cached_reply("k") == ({"score": 1}, 10, 5)


def test_writes_from_many_threads(storage, make_run, make_result):
    storage.create_run(make_run().run)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: storage.add_result("run-a", make_result(f"q{i}")), range(40)))
    assert len(storage.load_run("run-a").results) == 40


def test_unreadable_databases_are_refused(tmp_path):
    home = tmp_path / "old"
    home.mkdir()
    connection = sqlite3.connect(home / "ragprobe.db")
    connection.execute("PRAGMA user_version = 99")
    connection.close()
    with pytest.raises(StorageError, match="schema 99"):
        Storage(home)

    (home / "ragprobe.db").write_bytes(b"this is not a database" * 100)
    with pytest.raises(StorageError, match="Cannot open"):
        Storage(home)
