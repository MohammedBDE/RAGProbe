"""Hit@k, Recall@k and MRR against the reference sources."""

from __future__ import annotations

from ragprobe.documents import source_key
from ragprobe.metrics.base import not_applicable
from ragprobe.models import Context, SourceRef, TargetResponse, TestItem
from ragprobe.storage.records import ScoreRecord


class RetrievalMetric:
    """Checks whether the right pages were retrieved, and how high they ranked.

    A context matches a reference when the file name matches and, if the reference
    names a page, the page matches too. MRR looks at every returned context.
    """

    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.names = (f"hit@{k}", f"recall@{k}", "mrr")

    def score(self, item: TestItem, response: TargetResponse) -> list[ScoreRecord]:
        """Score one question; not applicable when it has no reference sources."""
        references = item.reference_sources
        if not references:
            return [not_applicable(name, "no reference sources") for name in self.names]

        top = response.contexts[: self.k]
        found = [ref for ref in references if any(_matches(ref, context) for context in top)]
        first_rank = next(
            (
                rank
                for rank, context in enumerate(response.contexts, start=1)
                if any(_matches(ref, context) for ref in references)
            ),
            None,
        )
        details = {"first_relevant_rank": first_rank, "retrieved": len(response.contexts)}
        values = (
            1.0 if found else 0.0,
            len(found) / len(references),
            1 / first_rank if first_rank else 0.0,
        )
        return [
            ScoreRecord(metric=name, value=value, details=details)
            for name, value in zip(self.names, values, strict=True)
        ]


def _matches(reference: SourceRef, context: Context) -> bool:
    if context.source is None or source_key(context.source) != source_key(reference.source):
        return False
    return reference.page is None or reference.page == context.page
