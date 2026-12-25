import json

import pytest

from ragprobe import runner
from ragprobe.config import ExecutionConfig, LoadedTarget, TargetConfig
from ragprobe.errors import AdapterError, ConfigError, JudgeError
from ragprobe.runner import RunOptions, ask_with_retries, run_evaluation
from ragprobe.storage import MetricStatus, RunStatus
from ragprobe.testset import save_testset

ANSWER = {
    "answer": "60 shekels",
    "contexts": [{"text": "The fee is 60 shekels", "source": "guide.pdf", "page": 2}],
    "citations": [{"quote": "fee is 60 shekels", "source": "guide.pdf", "page": 2}],
    "usage": {"input_tokens": 1000, "output_tokens": 100},
}


class ScriptedAdapter:
    def __init__(self, reply):
        self.reply = reply
        self.closed = False

    def ask(self, question):
        value = self.reply(question)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.closed = True


@pytest.fixture
def evaluate(tmp_path, storage, make_item, monkeypatch):
    def run(reply, judge=None, items=None, options=None, **config):
        adapter = ScriptedAdapter(reply)
        monkeypatch.setattr(runner, "create_adapter", lambda _: adapter)
        path = tmp_path / "set.jsonl"
        save_testset(path, items or [make_item(id="a"), make_item(id="b", language="ar")])
        values = {
            "name": "app",
            "adapter": {"type": "http", "url": "http://x"},
            "execution": {"backoff": 0},
            **config,
        }
        target = LoadedTarget(config=TargetConfig.model_validate(values), snapshot={"name": "app"})
        try:
            return run_evaluation(target, path, storage, judge, options)
        finally:
            assert adapter.closed

    return run


def judge_reply(schema, _):
    if "claims" in schema.model_fields:
        return {"claims": []}
    return {"reason": "ok", "verdict": "correct"}


def test_complete_run(evaluate, make_judge):
    pricing = {"input_per_mtok": 2, "output_per_mtok": 10}
    data = evaluate(
        lambda q: ANSWER,
        make_judge(judge_reply),
        options=RunOptions(git_commit="abc"),
        pricing=pricing,
    )
    assert data.run.status is RunStatus.COMPLETED
    assert (data.run.git_commit, data.run.judge_model) == ("abc", "fake-judge")
    assert data.run.config_snapshot["effective"]["k"] == 5
    first = data.results[0]
    assert first.cost_usd == pytest.approx(0.003)
    assert first.raw_output == ANSWER
    values = {score.metric: score.value for score in first.scores}
    assert values == {
        "hit@5": 1.0,
        "recall@5": 1.0,
        "mrr": 1.0,
        "citation_accuracy": 1.0,
        "citation_presence": 1.0,
        "correctness": 1.0,
        "faithfulness": None,
    }


def test_raw_outputs_are_written_to_the_run_folder(evaluate, storage):
    data = evaluate(lambda q: ANSWER)
    lines = (storage.run_dir(data.run.id) / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    assert {json.loads(line)["question_id"] for line in lines} == {"a", "b"}


def test_one_failing_question_does_not_stop_the_run(evaluate, make_item):
    items = [make_item(id="a", question="bad"), make_item(id="b")]
    data = evaluate(lambda q: AdapterError("broken") if q == "bad" else ANSWER, items=items)
    failed, passed = data.results
    assert data.run.status is RunStatus.COMPLETED
    assert (failed.status, failed.error, failed.scores) == ("error", "broken", [])
    assert passed.scores


def test_run_fails_when_nothing_was_answered(evaluate):
    data = evaluate(lambda q: AdapterError("no route"))
    assert data.run.status is RunStatus.FAILED
    assert "no route" in data.run.error


def test_malformed_response_is_a_target_error(evaluate):
    data = evaluate(lambda q: {"text": "wrong shape"})
    assert "contract" in data.results[0].error


def test_judge_failure_leaves_the_metric_unscored(evaluate, make_judge):
    data = evaluate(lambda q: ANSWER, make_judge(JudgeError("overloaded")))
    score = data.results[0].score("correctness")
    assert data.run.status is RunStatus.COMPLETED
    assert (score.value, score.status, score.reason) == (None, MetricStatus.ERROR, "overloaded")


def test_interrupted_run_keeps_its_answers(evaluate, storage, make_item):
    items = [make_item(id="a"), make_item(id="b", question="stop")]
    with pytest.raises(KeyboardInterrupt):
        evaluate(
            lambda q: KeyboardInterrupt() if q == "stop" else ANSWER,
            items=items,
            execution={"concurrency": 1},
        )
    [info] = storage.list_runs()
    assert info.status is RunStatus.INTERRUPTED
    assert [result.question_id for result in storage.load_run(info.id).results] == ["a"]


def test_setup_problems_are_found_before_a_run_is_created(tmp_path, storage, make_item):
    path = tmp_path / "set.jsonl"
    save_testset(path, [make_item()])
    config = TargetConfig.model_validate(
        {"name": "app", "adapter": {"type": "http", "url": "http://x"}, "docs_dir": "missing"}
    )
    with pytest.raises(ConfigError, match="missing"):
        run_evaluation(LoadedTarget(config=config, snapshot={}), path, storage)
    assert storage.list_runs() == []


def test_transient_errors_are_retried_with_growing_delays():
    outcomes = [AdapterError("t", retryable=True), AdapterError("t", retryable=True), ANSWER]
    delays = []
    _, response, _, attempts = ask_with_retries(
        ScriptedAdapter(lambda q: outcomes.pop(0)),
        "q",
        ExecutionConfig(retries=2, backoff=1),
        delays.append,
    )
    assert (response.answer, attempts) == ("60 shekels", 3)
    assert 0.75 <= delays[0] <= 1.25
    assert 1.5 <= delays[1] <= 2.5


@pytest.mark.parametrize(("retryable", "attempts"), [(True, 3), (False, 1)])
def test_retries_are_limited(retryable, attempts):
    adapter = ScriptedAdapter(lambda q: AdapterError("t", retryable=retryable))
    with pytest.raises(AdapterError) as caught:
        ask_with_retries(adapter, "q", ExecutionConfig(retries=2), lambda _: None)
    assert caught.value.attempts == attempts
