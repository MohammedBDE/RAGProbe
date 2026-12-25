"""Plain records of a run, used by every consumer and by exported JSON baselines."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ragprobe.models import Citation, Context, Language, ReviewStatus, SourceRef


class RunStatus(StrEnum):
    """Lifecycle of a run."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class ResultStatus(StrEnum):
    """Whether the target answered a question."""

    OK = "ok"
    ERROR = "error"


class MetricStatus(StrEnum):
    """Whether a metric produced a value.

    ``not_applicable`` means the metric has no meaning for the question;
    ``error`` means it should have a value but could not be computed.
    """

    OK = "ok"
    NOT_APPLICABLE = "not_applicable"
    ERROR = "error"


class ScoreRecord(BaseModel):
    """The value of one metric for one question."""

    model_config = ConfigDict(from_attributes=True)

    metric: str
    value: float | None = None
    status: MetricStatus = MetricStatus.OK
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    judge_cost_usd: float | None = None
    cached: bool = False


class ResultRecord(BaseModel):
    """One question of a run: what was asked, what came back and how it scored."""

    model_config = ConfigDict(from_attributes=True)

    question_id: str
    question: str
    reference_answer: str
    reference_sources: list[SourceRef]
    language: Language
    tags: list[str]
    review_status: ReviewStatus
    status: ResultStatus
    error: str | None = None
    attempts: int = 1
    answer: str | None = None
    contexts: list[Context] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    raw_output: Any = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    scores: list[ScoreRecord] = Field(default_factory=list)

    def score(self, metric: str) -> ScoreRecord | None:
        """Return the score of a metric, if it was measured."""
        return next((score for score in self.scores if score.metric == metric), None)


class RunInfo(BaseModel):
    """Everything about a run except its results."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    target_name: str
    status: RunStatus
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    testset_path: str
    testset_hash: str
    config_snapshot: dict[str, Any]
    git_commit: str | None = None
    ragprobe_version: str
    judge_model: str | None = None
    judge_prompt_version: str | None = None
    reviewed_only: bool = False
    artifacts_dir: str | None = None


class RunData(BaseModel):
    """A complete run."""

    run: RunInfo
    results: list[ResultRecord]
