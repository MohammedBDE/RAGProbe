import pytest

from ragprobe.compare import compare_runs
from ragprobe.errors import ConfigError
from ragprobe.gate import Thresholds, evaluate_gate, load_thresholds
from ragprobe.storage import RunStatus


def scored(make_run, make_result, run_id, values, metric="correctness", **run):
    results = [make_result(name, {metric: value}) for name, value in values.items()]
    return make_run(run_id, results, **run)


@pytest.fixture
def pair(make_run, make_result):
    def build(old, new, **kwargs):
        return (
            scored(make_run, make_result, "old", old),
            scored(make_run, make_result, "new", new, **kwargs),
        )

    return build


def delta_of(comparison, metric):
    return next(item for item in comparison.metrics if item.metric == metric)


def rules(**metrics):
    return Thresholds.model_validate({"metrics": metrics})


def test_deltas_use_only_questions_scored_in_both_runs(pair):
    old, new = pair({"a": 1.0, "b": 1.0, "gone": 0.0}, {"a": 1.0, "b": 0.5, "new": 1.0})
    comparison = compare_runs(old, new)
    delta = delta_of(comparison, "correctness")
    assert comparison.shared_questions == 2
    assert (delta.baseline.value, delta.candidate.value, delta.verdict) == (1.0, 0.75, "regressed")


def test_changes_list_the_biggest_drop_first(pair):
    old, new = pair(
        {"a": 0.0, "b": 1.0, "c": 1.0, "d": 1.0}, {"a": 1.0, "b": 0.0, "c": 0.5, "d": 1}
    )
    assert [change.question_id for change in compare_runs(old, new).questions] == ["b", "c", "a"]


def test_lower_latency_is_an_improvement(make_run, make_result):
    old = make_run("old", [make_result(latency_ms=200.0)])
    new = make_run("new", [make_result(latency_ms=100.0)])
    assert delta_of(compare_runs(old, new), "latency_p50_ms").verdict == "improved"


def test_warnings(pair):
    old, new = pair({"a": 1.0}, {"a": 1.0}, testset_hash="other", target_name="else")
    text = " ".join(compare_runs(old, new).warnings)
    assert "test sets differ" in text
    assert "Different targets" in text
    assert compare_runs(old, old).warnings == []


def test_judge_change_is_flagged(pair):
    old, new = pair({"a": 1.0}, {"a": 1.0})
    old.run.judge_model, new.run.judge_model = "one", "two"
    assert "judge" in compare_runs(old, new).warnings[0]


@pytest.mark.parametrize(("limit", "passed"), [(0.25, True), (0.2, False)])
def test_gate_allows_drops_up_to_the_limit(pair, limit, passed):
    old, new = pair({"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 0.5})
    assert evaluate_gate(old, new, rules(correctness={"max_drop": limit})).passed is passed


def test_gate_minimum(pair):
    old, new = pair({"a": 0.5}, {"a": 0.5})
    assert not evaluate_gate(old, new, rules(correctness={"min": 0.6})).passed
    assert evaluate_gate(old, new, rules(correctness={"min": 0.5})).passed


def test_gate_latency_percentage(make_run, make_result):
    old = make_run("old", [make_result(latency_ms=100.0)])
    new = make_run("new", [make_result(latency_ms=130.0)])
    for limit, passed in [(30, True), (25, False)]:
        thresholds = rules(latency_p95_ms={"max_increase_pct": limit})
        assert evaluate_gate(old, new, thresholds).passed is passed


def test_gate_fails_when_questions_disappear(pair):
    """Deleting failing questions must not look like an improvement."""
    old, new = pair({"a": 1.0, "b": 0.0, "c": 0.0}, {"a": 1.0})
    result = evaluate_gate(old, new, rules(correctness={"max_drop": 0.05}))
    assert not result.passed
    assert "only 1 questions scored" in result.checks[0].message


def test_gate_fails_when_a_metric_vanishes(pair, make_run, make_result):
    old, _ = pair({"a": 1.0}, {"a": 1.0})
    new = make_run("new", [make_result("a")])
    assert not evaluate_gate(old, new, rules(correctness={"max_drop": 0.05})).passed


def test_gate_fails_for_unfinished_runs(pair):
    old, new = pair({"a": 1.0}, {"a": 1.0}, status=RunStatus.INTERRUPTED)
    assert not evaluate_gate(old, new, rules(correctness={"max_drop": 1})).passed


def test_gate_rejects_unknown_metrics_and_unrelated_runs(pair):
    old, new = pair({"a": 1.0}, {"a": 1.0})
    with pytest.raises(ConfigError, match="Neither run measured 'typo'"):
        evaluate_gate(old, new, rules(typo={"max_drop": 0}))
    old, new = pair({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ConfigError, match="no questions in common"):
        evaluate_gate(old, new, rules(correctness={"max_drop": 0}))


@pytest.mark.parametrize(
    "text",
    [
        "metrics: {}",
        "metrics: {mrr: {}}",
        "metrics: {mrr: {max_increase: 1}}",
        "metrics: {error_rate: {max_drop: 1}}",
        "metrics: {mrr: {max_dorp: 1}}",
    ],
)
def test_meaningless_thresholds_are_rejected(tmp_path, text):
    path = tmp_path / "thresholds.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match="Invalid thresholds"):
        load_thresholds(path)


def test_shipped_thresholds_are_valid(project_root):
    assert "hit@5" in load_thresholds(project_root / "configs" / "thresholds.yaml").metrics
