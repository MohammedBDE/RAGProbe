import pytest

from ragprobe.formatting import format_metric
from ragprobe.metrics.aggregate import (
    failure_reasons,
    summarize,
    summarize_by_language,
    summarize_by_tag,
)
from ragprobe.metrics.performance import percentile
from ragprobe.storage import MetricStatus, ScoreRecord


def test_percentile_interpolates():
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)
    assert percentile([7], 95) == 7
    with pytest.raises(ValueError, match="empty"):
        percentile([], 50)


def test_unscored_questions_are_counted_but_not_averaged(make_result):
    results = [
        make_result("a", {"correctness": 1.0}),
        make_result("b", {"correctness": 0.0}),
        make_result("c", scores=None).model_copy(
            update={"scores": [ScoreRecord(metric="correctness", status=MetricStatus.ERROR)]}
        ),
    ]
    summary = summarize(results)["correctness"]
    assert (summary.value, summary.n, summary.errors) == (0.5, 2, 1)


def test_target_errors_only_affect_the_error_rate(make_result):
    failed = make_result("b", status="error", answer=None, latency_ms=None, error="down")
    summary = summarize([make_result("a", {"mrr": 1.0}), failed])
    assert summary["error_rate"].value == 0.5
    assert summary["mrr"].value == 1.0
    assert summary["latency_p50_ms"].n == 1
    assert "cost_per_question_usd" not in summary


def test_cost_uses_only_questions_that_report_it(make_result):
    summary = summarize([make_result("a", cost_usd=0.02), make_result("b")])
    assert summary["cost_per_question_usd"].value == 0.02
    assert summary["cost_per_question_usd"].n == 1


def test_breakdowns(make_result):
    results = [
        make_result("a", {"mrr": 1.0}, language="ar", tags=["x", "y", "x"]),
        make_result("b", {"mrr": 0.0}, language="he", tags=["x"]),
    ]
    languages, tags = summarize_by_language(results), summarize_by_tag(results)
    assert {name: s["mrr"].value for name, s in languages.items()} == {"ar": 1.0, "he": 0.0}
    assert (tags["x"]["mrr"].value, tags["x"]["mrr"].n) == (0.5, 2)
    assert tags["y"]["mrr"].value == 1.0


def test_empty_run_has_no_metrics():
    assert summarize([]) == {}


def test_failure_reasons(make_result):
    assert failure_reasons(make_result(scores={"hit@5": 1.0, "mrr": 0.2})) == []
    assert failure_reasons(make_result(scores={"hit@5": 0.0})) == ["hit@5 0.00"]
    assert "down" in failure_reasons(make_result(status="error", error="down"))[0]


@pytest.mark.parametrize(
    ("name", "value", "signed", "text"),
    [
        ("mrr", 0.5, False, "0.500"),
        ("mrr", -0.5, True, "-0.500"),
        ("error_rate", 0.05, True, "+5.0%"),
        ("latency_p50_ms", 1234.5, False, "1,234 ms"),
        ("cost_per_question_usd", -0.001, True, "-$0.00100"),
        ("cost_per_question_usd", 0.001, True, "+$0.00100"),
        ("mrr", None, False, "n/a"),
    ],
)
def test_formatting(name, value, signed, text):
    assert format_metric(name, value, signed=signed) == text
