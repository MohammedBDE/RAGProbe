"""Turning per-question scores into run-level numbers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from pydantic import BaseModel

from ragprobe.metrics.performance import percentile
from ragprobe.storage.records import MetricStatus, ResultRecord, ResultStatus

ERROR_RATE = "error_rate"
LATENCY_P50 = "latency_p50_ms"
LATENCY_P95 = "latency_p95_ms"
COST = "cost_per_question_usd"
LOWER_IS_BETTER = frozenset({ERROR_RATE, LATENCY_P50, LATENCY_P95, COST})

_ORDER = (
    "correctness",
    "faithfulness",
    "citation_accuracy",
    "citation_presence",
    "hit@",
    "recall@",
    "mrr",
    "semantic_similarity",
    ERROR_RATE,
    LATENCY_P50,
    LATENCY_P95,
    COST,
)
# A question counts as failed when one of these is below 1.
_MUST_BE_PERFECT = ("correctness", "faithfulness", "citation_accuracy", "hit@")


class MetricSummary(BaseModel):
    """A metric over a group of questions.

    ``n`` is how many questions the value is based on. ``errors`` counts questions that
    should have been scored but could not be; they are left out of the value.
    """

    value: float | None
    n: int
    errors: int = 0
    not_applicable: int = 0


Summary = dict[str, MetricSummary]


def summarize(results: Sequence[ResultRecord]) -> Summary:
    """Average every metric over a group of results.

    Questions the target failed to answer have no scores. They show up in
    ``error_rate`` instead of being counted as zeros or silently dropped.
    """
    values: dict[str, list[float]] = defaultdict(list)
    skipped: dict[str, dict[MetricStatus, int]] = defaultdict(lambda: defaultdict(int))
    names: set[str] = set()
    for result in results:
        for score in result.scores:
            names.add(score.metric)
            if score.status is MetricStatus.OK and score.value is not None:
                values[score.metric].append(score.value)
            else:
                skipped[score.metric][score.status] += 1

    summary = {
        name: MetricSummary(
            value=_mean(values[name]),
            n=len(values[name]),
            errors=skipped[name][MetricStatus.ERROR],
            not_applicable=skipped[name][MetricStatus.NOT_APPLICABLE],
        )
        for name in names
    }
    if results:
        failures = sum(result.status is ResultStatus.ERROR for result in results)
        summary[ERROR_RATE] = MetricSummary(value=failures / len(results), n=len(results))
    if latencies := [r.latency_ms for r in results if r.latency_ms is not None]:
        for name, percent in ((LATENCY_P50, 50), (LATENCY_P95, 95)):
            summary[name] = MetricSummary(value=percentile(latencies, percent), n=len(latencies))
    if costs := [r.cost_usd for r in results if r.cost_usd is not None]:
        summary[COST] = MetricSummary(value=_mean(costs), n=len(costs))
    return dict(sorted(summary.items(), key=lambda pair: metric_order(pair[0])))


def summarize_by_language(results: Iterable[ResultRecord]) -> dict[str, Summary]:
    """Summarize each language separately."""
    groups: dict[str, list[ResultRecord]] = defaultdict(list)
    for result in results:
        groups[result.language.value].append(result)
    return {name: summarize(groups[name]) for name in sorted(groups)}


def summarize_by_tag(results: Iterable[ResultRecord]) -> dict[str, Summary]:
    """Summarize each tag separately. A question counts towards every tag it has."""
    groups: dict[str, list[ResultRecord]] = defaultdict(list)
    for result in results:
        for tag in dict.fromkeys(result.tags):
            groups[tag].append(result)
    return {name: summarize(groups[name]) for name in sorted(groups)}


def failure_reasons(result: ResultRecord) -> list[str]:
    """Explain why a question counts as failed. Empty when it passed."""
    if result.status is ResultStatus.ERROR:
        return [f"target error: {result.error}"]
    return [
        f"{score.metric} {score.value:.2f}"
        for score in result.scores
        if score.value is not None and score.value < 1 and score.metric.startswith(_MUST_BE_PERFECT)
    ]


def metric_order(name: str) -> tuple[int, str]:
    """Sort key that lists quality first and performance last."""
    for position, prefix in enumerate(_ORDER):
        if name.startswith(prefix):
            return position, name
    return len(_ORDER), name


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
