"""The metric interface."""

from __future__ import annotations

from typing import Protocol

from ragprobe.models import TargetResponse, TestItem
from ragprobe.storage.records import MetricStatus, ScoreRecord


class Metric(Protocol):
    """Scores one answer. Implementations must be safe to call from several threads."""

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the scores this metric produces."""
        ...

    def score(self, item: TestItem, response: TargetResponse) -> list[ScoreRecord]:
        """Return one record per name. May raise a RagProbeError when scoring fails."""
        ...


def not_applicable(metric: str, reason: str) -> ScoreRecord:
    """Build the record for a metric that has no meaning for a question."""
    return ScoreRecord(metric=metric, status=MetricStatus.NOT_APPLICABLE, reason=reason)
