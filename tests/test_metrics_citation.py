import pytest

from ragprobe.documents import DocumentStore
from ragprobe.metrics.citation import CitationMetric, quote_similarity
from ragprobe.models import TargetResponse
from ragprobe.storage import MetricStatus

ARABIC_PAGE = "يَفتحُ المتحفُ أبوابَهُ من الساعة العاشرة صباحًا حتى السادسة مساءً"


def respond(*citations, contexts=()):
    return TargetResponse(answer="a", citations=list(citations), contexts=list(contexts))


def score(metric, item, response):
    return {record.metric: record for record in metric.score(item, response)}


@pytest.fixture
def documents(tmp_path):
    (tmp_path / "guide.txt").write_text(
        f"The annual fee is 60 shekels for visitors from other towns.\f{ARABIC_PAGE}",
        encoding="utf-8",
    )
    return DocumentStore(tmp_path)


def test_share_of_quotes_found_on_the_cited_page(documents, make_item):
    response = respond(
        {"quote": "The annual fee is 60 shekels", "source": "guide.txt", "page": 1},
        {"quote": "The annual fee is 60 shekels", "source": "guide.txt", "page": 2},
    )
    record = score(CitationMetric(documents), make_item(), response)["citation_accuracy"]
    assert record.value == 0.5
    assert [check["found"] for check in record.details["citations"]] == [True, False]


def test_arabic_spelling_variants_match(documents, make_item):
    quote = "يفتح المتحف ابوابه من الساعه العاشره صباحا"
    response = respond({"quote": quote, "source": "guide.txt", "page": 2})
    record = score(CitationMetric(documents), make_item(), response)["citation_accuracy"]
    assert record.value == 1.0


def test_missing_page_or_source_is_not_found(documents, make_item):
    for source, page in [("guide.txt", 9), ("other.txt", 1), (None, None)]:
        response = respond({"quote": "The annual fee", "source": source, "page": page})
        record = score(CitationMetric(documents), make_item(), response)["citation_accuracy"]
        assert record.value == 0.0


def test_without_documents_contexts_from_the_cited_page_are_used(make_item):
    contexts = [{"text": "The annual fee is 60 shekels", "source": "guide.pdf", "page": 2}]
    quote = {"quote": "annual fee is 60 shekels", "source": "guide.pdf"}
    for page, value in [(2, 1.0), (3, 0.0)]:
        response = respond({**quote, "page": page}, contexts=contexts)
        record = score(CitationMetric(), make_item(), response)["citation_accuracy"]
        assert record.value == value
        assert record.details["citations"][0]["checked_against"] == "contexts"


def test_presence_reveals_answers_without_citations(make_item):
    result = score(CitationMetric(), make_item(), respond())
    assert result["citation_accuracy"].status is MetricStatus.NOT_APPLICABLE
    assert result["citation_presence"].value == 0.0


def test_unanswerable_question_needs_no_citation(make_item):
    result = score(CitationMetric(), make_item(reference_sources=[]), respond())
    assert result["citation_presence"].status is MetricStatus.NOT_APPLICABLE


def test_fuzzy_match_forgives_extraction_noise():
    page = "Operating profit margin rose to 22 percent in the fourth quarter of the year"
    similarity, problem = quote_similarity("Operating proflt margin rose to 22 percent", page)
    assert similarity >= 90
    assert problem is None


def test_changed_number_is_not_forgiven():
    page = "Operating profit margin rose to 22 percent in the fourth quarter of the year"
    _, problem = quote_similarity("Operating profit margin rose to 23 percent", page)
    assert "23" in problem


def test_short_quotes_must_match_whole_words():
    assert quote_similarity("fee", "the coffee is free")[0] == 0.0
    assert quote_similarity("fee", "the fee is low")[0] == 100.0


def test_quote_longer_than_the_page_is_not_supported_by_a_fragment():
    quote = "The annual fee is waived for everyone and the library pays you instead"
    similarity, _ = quote_similarity(quote, "The annual fee is waived")
    assert similarity < 90


@pytest.mark.parametrize("quote", ["", "...", "  "])
def test_empty_quotes_never_match(quote):
    assert quote_similarity(quote, "text") == (0.0, "the quote is empty")
