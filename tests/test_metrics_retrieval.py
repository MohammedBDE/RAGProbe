import pytest

from ragprobe.metrics.retrieval import RetrievalMetric
from ragprobe.models import TargetResponse
from ragprobe.storage import MetricStatus


def score(item, pages, k=3):
    contexts = [{"text": "t", "source": source, "page": page} for source, page in pages]
    records = RetrievalMetric(k).score(item, TargetResponse(answer="a", contexts=contexts))
    return {record.metric: record.value for record in records}


def test_relevant_page_at_rank_two(make_item):
    result = score(make_item(), [("guide.pdf", 9), ("guide.pdf", 2)])
    assert result == {"hit@3": 1.0, "recall@3": 1.0, "mrr": 0.5}


def test_recall_counts_distinct_references(make_item):
    item = make_item(
        reference_sources=[{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 1}]
    )
    result = score(item, [("a.pdf", 1), ("a.pdf", 1)])
    assert result["recall@3"] == 0.5
    assert result["hit@3"] == 1.0


def test_match_below_k_only_counts_for_mrr(make_item):
    result = score(make_item(), [("x.pdf", 1)] * 3 + [("guide.pdf", 2)])
    assert result == {"hit@3": 0.0, "recall@3": 0.0, "mrr": 0.25}


def test_nothing_retrieved_scores_zero(make_item):
    assert set(score(make_item(), []).values()) == {0.0}


@pytest.mark.parametrize(
    ("source", "page", "hit"),
    [
        ("docs/GUIDE.pdf", 2, 1.0),
        (r"C:\docs\guide.pdf", 2, 1.0),
        ("guide.pdf", None, 0.0),
        (None, 2, 0.0),
        ("other.pdf", 2, 0.0),
    ],
)
def test_source_matching(make_item, source, page, hit):
    assert score(make_item(), [(source, page)])["hit@3"] == hit


def test_reference_without_page_matches_any_page(make_item):
    item = make_item(reference_sources=[{"source": "guide.pdf"}])
    assert score(item, [("guide.pdf", 7)])["hit@3"] == 1.0


def test_unanswerable_question_is_not_applicable(make_item):
    records = RetrievalMetric(3).score(make_item(reference_sources=[]), TargetResponse(answer="a"))
    assert {record.status for record in records} == {MetricStatus.NOT_APPLICABLE}
