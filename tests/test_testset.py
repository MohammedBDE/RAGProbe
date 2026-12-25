import json
from pathlib import Path

import pytest

from ragprobe.errors import ConfigError
from ragprobe.testset import load_testset, save_testset, testset_hash

EXAMPLE = Path(__file__).parent.parent / "data" / "examples" / "demo.jsonl"


def test_round_trip_keeps_arabic_readable(tmp_path, make_item):
    path = tmp_path / "set.jsonl"
    items = [make_item(question="ما السعر؟", language="ar")]
    save_testset(path, items)
    assert "ما السعر؟" in path.read_text(encoding="utf-8")
    assert load_testset(path) == items


def test_reviewed_only_filters(tmp_path, make_item):
    path = tmp_path / "set.jsonl"
    save_testset(path, [make_item(id="a", status="reviewed"), make_item(id="b")])
    assert [item.id for item in load_testset(path, reviewed_only=True)] == ["a"]


def test_reviewed_only_without_reviewed_items_fails(tmp_path, make_item):
    path = tmp_path / "set.jsonl"
    save_testset(path, [make_item()])
    with pytest.raises(ConfigError, match="no reviewed items"):
        load_testset(path, reviewed_only=True)


def test_errors_point_at_the_line(tmp_path, make_item):
    good = json.dumps(make_item().model_dump(mode="json"))
    path = tmp_path / "set.jsonl"
    for bad, message in [("{oops", "invalid JSON"), ('{"id": "x"}', "question"), (good, "dup")]:
        path.write_text(f"{good}\n\n{bad}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=rf":3: .*{message}|:3: (?s:.)*{message}"):
            load_testset(path)


def test_empty_and_missing_files_fail(tmp_path):
    path = tmp_path / "set.jsonl"
    with pytest.raises(ConfigError, match="not found"):
        load_testset(path)
    path.write_text("\n")
    with pytest.raises(ConfigError, match="empty"):
        load_testset(path)


def test_hash_tracks_content_not_order_or_review_status(make_item):
    a, b = make_item(id="a"), make_item(id="b")
    assert testset_hash([a, b]) == testset_hash([b, a])
    assert testset_hash([a]) == testset_hash([make_item(id="a", status="reviewed")])
    assert testset_hash([a]) != testset_hash([make_item(id="a", reference_answer="other")])


def test_example_set_covers_every_language():
    items = load_testset(EXAMPLE)
    assert {item.language.value for item in items} == {"ar", "he", "en"}
