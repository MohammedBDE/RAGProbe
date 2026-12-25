"""Comparing two runs question by question."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from ragprobe.metrics.aggregate import (
    LOWER_IS_BETTER,
    MetricSummary,
    metric_order,
    summarize,
)
from ragprobe.storage.records import ResultRecord, RunData, RunStatus

_TOLERANCE = 1e-9


class MetricDelta(BaseModel):
    """How one metric changed. ``value`` fields cover the questions behind each side."""

    metric: str
    baseline: MetricSummary
    candidate: MetricSummary
    delta: float | None

    @property
    def verdict(self) -> str:
        """``improved``, ``regressed``, ``unchanged`` or ``unknown``."""
        if self.delta is None:
            return "unknown"
        if abs(self.delta) <= _TOLERANCE:
            return "unchanged"
        better = self.delta < 0 if self.metric in LOWER_IS_BETTER else self.delta > 0
        return "improved" if better else "regressed"


class QuestionDelta(BaseModel):
    """A question whose score changed between the runs."""

    question_id: str
    question: str
    language: str
    metric: str
    baseline: float
    candidate: float

    @property
    def delta(self) -> float:
        """Change from baseline to candidate."""
        return self.candidate - self.baseline


class Comparison(BaseModel):
    """The difference between a baseline and a candidate run."""

    baseline_id: str
    candidate_id: str
    shared_questions: int
    metrics: list[MetricDelta]
    questions: list[QuestionDelta]
    warnings: list[str]


def compare_runs(baseline: RunData, candidate: RunData) -> Comparison:
    """Compare two runs on the questions they share.

    Per-question metrics use only questions that both runs scored, so a delta never
    comes from averaging over different questions. ``questions`` lists every changed
    score, biggest drop first.
    """
    old = {result.question_id: result for result in baseline.results}
    new = {result.question_id: result for result in candidate.results}
    shared = [question_id for question_id in old if question_id in new]
    old_shared = [old[question_id] for question_id in shared]
    new_shared = [new[question_id] for question_id in shared]

    old_summary, new_summary = summarize(old_shared), summarize(new_shared)
    names = sorted({*old_summary, *new_summary}, key=metric_order)
    metrics = [
        _compare_metric(name, old_shared, new_shared, old_summary, new_summary) for name in names
    ]
    return Comparison(
        baseline_id=baseline.run.id,
        candidate_id=candidate.run.id,
        shared_questions=len(shared),
        metrics=metrics,
        questions=_changed_questions(old_shared, new_shared),
        warnings=_warnings(baseline, candidate, len(shared)),
    )


def _compare_metric(
    name: str,
    old: Sequence[ResultRecord],
    new: Sequence[ResultRecord],
    old_summary: dict[str, MetricSummary],
    new_summary: dict[str, MetricSummary],
) -> MetricDelta:
    empty = MetricSummary(value=None, n=0)
    before = old_summary.get(name, empty)
    after = new_summary.get(name, empty)
    if any(result.score(name) for result in (*old, *new)):
        pairs = _paired_values(name, old, new)
        before = before.model_copy(update=_mean_of([pair[0] for pair in pairs]))
        after = after.model_copy(update=_mean_of([pair[1] for pair in pairs]))
    known = before.value is not None and after.value is not None
    delta = after.value - before.value if known else None
    return MetricDelta(metric=name, baseline=before, candidate=after, delta=delta)


def _paired_values(
    name: str, old: Sequence[ResultRecord], new: Sequence[ResultRecord]
) -> list[tuple[float, float]]:
    pairs = []
    for before, after in zip(old, new, strict=True):
        left, right = before.score(name), after.score(name)
        if left and right and left.value is not None and right.value is not None:
            pairs.append((left.value, right.value))
    return pairs


def _mean_of(values: Sequence[float]) -> dict[str, float | int | None]:
    return {"value": sum(values) / len(values) if values else None, "n": len(values)}


def _changed_questions(
    old: Sequence[ResultRecord], new: Sequence[ResultRecord]
) -> list[QuestionDelta]:
    changes = []
    for before, after in zip(old, new, strict=True):
        for score in before.scores:
            other = after.score(score.metric)
            if score.value is None or other is None or other.value is None:
                continue
            if abs(other.value - score.value) > _TOLERANCE:
                changes.append(
                    QuestionDelta(
                        question_id=before.question_id,
                        question=before.question,
                        language=before.language.value,
                        metric=score.metric,
                        baseline=score.value,
                        candidate=other.value,
                    )
                )
    return sorted(changes, key=lambda change: (change.delta, change.question_id))


def _warnings(baseline: RunData, candidate: RunData, shared: int) -> list[str]:
    old, new = baseline.run, candidate.run
    warnings = []
    if old.testset_hash != new.testset_hash:
        warnings.append(
            f"The test sets differ. Only the {shared} shared questions are compared "
            f"(baseline has {len(baseline.results)}, candidate has {len(candidate.results)}), "
            "and shared questions may have been edited."
        )
    if old.target_name != new.target_name:
        warnings.append(f"Different targets: {old.target_name} and {new.target_name}.")
    if old.judge_model and new.judge_model:
        old_judge = (old.judge_model, old.judge_prompt_version, _judge_settings(baseline))
        new_judge = (new.judge_model, new.judge_prompt_version, _judge_settings(candidate))
        if old_judge != new_judge:
            warnings.append("The judge model, settings or prompts differ, which can shift scores.")
    for run in (old, new):
        if run.status is not RunStatus.COMPLETED:
            warnings.append(f"Run {run.id} is {run.status}, so its results may be incomplete.")
    return warnings


def _judge_settings(data: RunData) -> object:
    return data.run.config_snapshot.get("effective", {}).get("judge")
