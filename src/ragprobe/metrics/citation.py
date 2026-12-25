"""Citation accuracy: does each quote exist where the target says it does?"""

from __future__ import annotations

from rapidfuzz import fuzz

from ragprobe.documents import DocumentStore, source_key
from ragprobe.metrics.base import not_applicable
from ragprobe.models import Citation, TargetResponse, TestItem
from ragprobe.storage.records import ScoreRecord
from ragprobe.textnorm import extract_numbers, normalize

DEFAULT_THRESHOLD = 90.0
# Fuzzy matching is unreliable on short strings, so these must match exactly.
MIN_FUZZY_LENGTH = 20


class CitationMetric:
    """Reports the share of quotes found in the cited page, and whether any were given.

    Quotes are checked against the original documents when ``documents`` is available,
    otherwise against the retrieved contexts from the cited page.
    """

    names = ("citation_accuracy", "citation_presence")

    def __init__(
        self, documents: DocumentStore | None = None, threshold: float = DEFAULT_THRESHOLD
    ) -> None:
        self.documents = documents
        self.threshold = threshold

    def score(self, item: TestItem, response: TargetResponse) -> list[ScoreRecord]:
        """Score one answer."""
        return [self._accuracy(response), _presence(item, response)]

    def _accuracy(self, response: TargetResponse) -> ScoreRecord:
        if not response.citations:
            return not_applicable("citation_accuracy", "the answer has no citations")
        checks = [self._check(citation, response) for citation in response.citations]
        found = sum(check["found"] is True for check in checks)
        return ScoreRecord(
            metric="citation_accuracy",
            value=found / len(checks),
            reason=f"{found} of {len(checks)} quotes found in the cited source",
            details={"citations": checks},
        )

    def _check(self, citation: Citation, response: TargetResponse) -> dict[str, object]:
        checked_against = "document" if self.documents else "contexts"
        text = self._cited_text(citation, response)
        if text is None:
            similarity, problem = 0.0, f"cited page not found in the {checked_against}"
        else:
            similarity, problem = quote_similarity(citation.quote, text)
        found = problem is None and similarity >= self.threshold
        if not found and problem is None:
            problem = "quote not found on the cited page"
        return {
            "quote": citation.quote,
            "source": citation.source,
            "page": citation.page,
            "found": found,
            "similarity": round(similarity, 1),
            "checked_against": checked_against,
            "problem": problem,
        }

    def _cited_text(self, citation: Citation, response: TargetResponse) -> str | None:
        if citation.source is None:
            return None
        if self.documents:
            return self.documents.text(citation.source, citation.page)
        texts = [
            context.text
            for context in response.contexts
            if context.source is not None
            and source_key(context.source) == source_key(citation.source)
            and (citation.page is None or context.page == citation.page)
        ]
        return "\n".join(texts) if texts else None


def quote_similarity(quote: str, text: str) -> tuple[float, str | None]:
    """Return how well a quote matches its best position in a text (0-100), and any problem.

    Fuzzy matching forgives extraction noise but would also forgive a changed digit,
    so every number in the quote must appear in the text.
    """
    needle, haystack = normalize(quote), normalize(text)
    if not needle:
        return 0.0, "the quote is empty"
    if f" {needle} " in f" {haystack} ":
        return 100.0, None
    if len(needle) < MIN_FUZZY_LENGTH:
        return 0.0, "short quote without an exact match"
    # partial_ratio looks for the shorter text in the longer one, whichever that is.
    compare = fuzz.partial_ratio if len(needle) <= len(haystack) else fuzz.ratio
    similarity = compare(needle, haystack)
    missing = extract_numbers(quote) - extract_numbers(text)
    if missing:
        return similarity, f"numbers not on the cited page: {', '.join(sorted(missing))}"
    return similarity, None


def _presence(item: TestItem, response: TargetResponse) -> ScoreRecord:
    if not item.reference_sources:
        return not_applicable("citation_presence", "the documents do not contain the answer")
    return ScoreRecord(metric="citation_presence", value=1.0 if response.citations else 0.0)
