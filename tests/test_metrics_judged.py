import pytest

from ragprobe.errors import JudgeError
from ragprobe.metrics.correctness import CorrectnessMetric
from ragprobe.metrics.faithfulness import FaithfulnessMetric
from ragprobe.metrics.similarity import SimilarityMetric
from ragprobe.models import TargetResponse
from ragprobe.storage import MetricStatus

RESPONSE = TargetResponse(answer="60 shekels", contexts=[{"text": "The fee is 60 shekels"}])


def claim(supported):
    return {
        "claim": "c",
        "reason": "r",
        "context_number": 1 if supported else None,
        "supported": supported,
    }


@pytest.mark.parametrize(
    ("verdict", "value"), [("incorrect", 0.0), ("partially_correct", 0.5), ("correct", 1.0)]
)
def test_correctness_levels(make_judge, make_item, verdict, value):
    judge = make_judge({"reason": "because", "verdict": verdict})
    [record] = CorrectnessMetric(judge).score(make_item(), RESPONSE)
    assert (record.value, record.reason) == (value, "because")
    assert record.judge_cost_usd == pytest.approx(0.002)


def test_correctness_prompt_carries_question_reference_and_answer(make_judge, make_item):
    judge = make_judge({"reason": "", "verdict": "correct"})
    CorrectnessMetric(judge).score(make_item(), RESPONSE)
    assert judge.provider.calls == [
        {
            "question": "What is the fee?",
            "reference_answer": "60 shekels",
            "answer": "60 shekels",
        }
    ]


def test_faithfulness_is_the_share_of_supported_claims(make_judge, make_item):
    judge = make_judge({"claims": [claim(True), claim(True), claim(False)]})
    [record] = FaithfulnessMetric(judge).score(make_item(), RESPONSE)
    assert record.value == pytest.approx(2 / 3)
    assert len(record.details["claims"]) == 3
    assert judge.provider.calls[0]["contexts"] == [{"number": 1, "text": "The fee is 60 shekels"}]


def test_answer_without_claims_is_not_applicable(make_judge, make_item):
    [record] = FaithfulnessMetric(make_judge({"claims": []})).score(make_item(), RESPONSE)
    assert record.status is MetricStatus.NOT_APPLICABLE


def test_identical_requests_are_answered_from_the_cache(make_judge, make_item):
    judge = make_judge({"reason": "", "verdict": "correct"})
    metric = CorrectnessMetric(judge)
    metric.score(make_item(), RESPONSE)
    [repeat] = metric.score(make_item(), RESPONSE)
    assert (repeat.cached, repeat.judge_cost_usd) == (True, 0.0)
    assert len(judge.provider.calls) == 1


def test_cache_depends_on_input_model_and_settings(make_judge, make_item):
    judge = make_judge({"reason": "", "verdict": "correct"})
    metric = CorrectnessMetric(judge)
    metric.score(make_item(), RESPONSE)
    metric.score(make_item(reference_answer="70"), RESPONSE)
    judge.provider.model = "other"
    metric.score(make_item(), RESPONSE)
    judge.provider.settings = "effort=high"
    metric.score(make_item(), RESPONSE)
    assert len(judge.provider.calls) == 4


def test_failures_are_not_cached(make_judge, make_item):
    judge = make_judge(JudgeError("down"))
    metric = CorrectnessMetric(judge)
    with pytest.raises(JudgeError):
        metric.score(make_item(), RESPONSE)
    judge.provider.reply = {"reason": "", "verdict": "correct"}
    assert metric.score(make_item(), RESPONSE)[0].value == 1.0


@pytest.mark.parametrize(
    ("vectors", "value"),
    [([[1, 0], [1, 0]], 1.0), ([[1, 0], [0, 1]], 0.0), ([[1, 0], [-1, 0]], 0.0), ([[0], [0]], 0.0)],
)
def test_similarity_is_clipped_cosine(make_item, vectors, value):
    [record] = SimilarityMetric(lambda texts: vectors).score(make_item(), RESPONSE)
    assert record.value == pytest.approx(value)
