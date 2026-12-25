"""Report, export, API and dashboard."""

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from ragprobe.api.app import app
from ragprobe.dashboard.frames import filter_results, questions_frame
from ragprobe.errors import StorageError
from ragprobe.exchange import export_run, load_run_reference
from ragprobe.report import render_report


@pytest.fixture
def stored(storage, make_run, make_result):
    """Two runs in the database: the second one got question 'a' wrong."""
    for run_id, value in (("run-a", 1.0), ("run-b", 0.0)):
        storage.create_run(make_run(run_id).run)
        for question_id, language, score in (("a", "ar", value), ("b", "en", 1.0)):
            result = make_result(
                question_id,
                {"correctness": score, "hit@5": 1.0},
                language=language,
                question="ما الرسوم؟" if language == "ar" else "What is the fee?",
                contexts=[{"text": "The fee is 60", "source": "guide.pdf", "page": 2}],
            )
            storage.add_result(run_id, result)
    return storage


def test_report_escapes_target_output(make_run, make_result):
    attack = "<script>alert(1)</script>"
    result = make_result(answer=attack, contexts=[{"text": attack}], scores={"mrr": 1.0})
    html = render_report(make_run(results=[result]))
    assert attack not in html
    assert "&lt;script&gt;" in html


def test_report_lists_failures_first_and_warns_about_unreviewed(make_run, make_result):
    good = make_result("good", {"hit@5": 1.0})
    bad = make_result("bad", {"hit@5": 0.0}, review_status="needs_review")
    html = render_report(make_run(results=[good, bad]))
    assert html.index("· bad ·") < html.index("· good ·")
    assert "1 of 2 test items have not been reviewed" in html


def test_report_says_when_answers_were_not_graded(make_run, make_result):
    results = [make_result(scores={"hit@5": 1.0})]
    assert "can pass with a wrong answer" in render_report(make_run(results=results))
    judged = make_run(results=results, judge_model="m")
    assert "can pass with a wrong answer" not in render_report(judged)


def test_report_of_a_failed_run(make_run, make_result):
    failed = make_result(status="error", error="down", answer=None, latency_ms=None)
    assert "target error: down" in render_report(make_run(results=[failed], error="failed"))


def test_export_round_trip(tmp_path, stored):
    path = tmp_path / "baselines" / "run.json"
    export_run(stored.load_run("run-a"), path)
    assert load_run_reference(str(path), stored) == stored.load_run("run-a")
    path.write_text("{}")
    with pytest.raises(StorageError, match="not a run exported"):
        load_run_reference(str(path), stored)
    with pytest.raises(StorageError, match="not found"):
        load_run_reference("missing.json", stored)


def test_api(stored):
    client = TestClient(app)
    assert {run["id"] for run in client.get("/runs").json()} == {"run-a", "run-b"}
    assert len(client.get("/runs/run-a").json()["results"]) == 2
    summary = client.get("/runs/run-b/summary").json()
    assert summary["by_language"]["ar"]["correctness"]["value"] == 0
    comparison = client.get("/compare", params={"baseline": "run-a", "candidate": "run-b"}).json()
    assert comparison["questions"][0]["question_id"] == "a"
    assert client.get("/runs/nope").status_code == 404


def test_question_filters(make_result):
    results = [
        make_result("a", {"hit@5": 0.0}, language="ar", tags=["x"]),
        make_result("b", {"hit@5": 1.0}, language="en", tags=["y"]),
    ]
    assert [r.question_id for r in filter_results(results, languages=["en"])] == ["b"]
    assert [r.question_id for r in filter_results(results, tags=["x"])] == ["a"]
    assert [r.question_id for r in filter_results(results, failed_only=True)] == ["a"]
    assert len(filter_results(results)) == 2


def test_question_table_handles_missing_scores(make_result):
    frame = questions_frame([make_result("a", {"mrr": 1.0}), make_result("b", latency_ms=None)])
    assert list(frame["mrr"].isna()) == [False, True]


def dashboard(project_root):
    script = project_root / "src" / "ragprobe" / "dashboard" / "app.py"
    page = AppTest.from_file(str(script), default_timeout=60).run()
    assert not page.exception
    return page


def test_dashboard_without_runs(project_root):
    assert "ragprobe run" in dashboard(project_root).code[0].value


def test_dashboard_with_runs(project_root, stored):
    page = dashboard(project_root)
    assert "correctness" in [metric.label for metric in page.metric]
    page.toggle[0].set_value(True).run()
    assert not page.exception
