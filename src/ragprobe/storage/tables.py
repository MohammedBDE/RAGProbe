"""SQLAlchemy tables."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Dialect,
    ForeignKey,
    MetaData,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Bump when the tables change; Storage refuses databases written by another version.
SCHEMA_VERSION = 1


class UtcDateTime(TypeDecorator[datetime]):
    """SQLite drops time zones, so store UTC and put the zone back when reading."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        """Convert to naive UTC."""
        return value.astimezone(UTC).replace(tzinfo=None) if value else None

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        """Mark the stored value as UTC."""
        return value.replace(tzinfo=UTC) if value else None


class Base(DeclarativeBase):
    """Declarative base."""

    metadata = MetaData()
    type_annotation_map = {  # noqa: RUF012 - defined by SQLAlchemy as a plain attribute
        dict[str, Any]: JSON,
        list[Any]: JSON,
        datetime: UtcDateTime,
    }


class RunRow(Base):
    """One execution of a test set against one target."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    target_name: Mapped[str] = mapped_column(index=True)
    status: Mapped[str]
    started_at: Mapped[datetime] = mapped_column(index=True)
    finished_at: Mapped[datetime | None]
    error: Mapped[str | None] = mapped_column(Text)
    testset_path: Mapped[str]
    testset_hash: Mapped[str]
    config_snapshot: Mapped[dict[str, Any]]
    git_commit: Mapped[str | None]
    ragprobe_version: Mapped[str]
    judge_model: Mapped[str | None]
    judge_prompt_version: Mapped[str | None]
    reviewed_only: Mapped[bool]
    artifacts_dir: Mapped[str | None]

    results: Mapped[list[ResultRow]] = relationship(
        cascade="all, delete-orphan", order_by="ResultRow.id"
    )


class ResultRow(Base):
    """One question of a run. The question is copied so test set edits don't rewrite history."""

    __tablename__ = "results"
    __table_args__ = (UniqueConstraint("run_id", "question_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"))
    question_id: Mapped[str]
    question: Mapped[str] = mapped_column(Text)
    reference_answer: Mapped[str] = mapped_column(Text)
    reference_sources: Mapped[list[Any]]
    language: Mapped[str]
    tags: Mapped[list[Any]]
    review_status: Mapped[str]
    status: Mapped[str]
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int]
    answer: Mapped[str | None] = mapped_column(Text)
    contexts: Mapped[list[Any]]
    citations: Mapped[list[Any]]
    raw_output: Mapped[Any] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[float | None]
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    cost_usd: Mapped[float | None]

    scores: Mapped[list[ScoreRow]] = relationship(
        cascade="all, delete-orphan", order_by="ScoreRow.id"
    )


class ScoreRow(Base):
    """One metric of one result."""

    __tablename__ = "metric_scores"
    __table_args__ = (UniqueConstraint("result_id", "metric"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    result_id: Mapped[int] = mapped_column(ForeignKey("results.id", ondelete="CASCADE"))
    metric: Mapped[str]
    value: Mapped[float | None]
    status: Mapped[str]
    reason: Mapped[str | None] = mapped_column(Text)
    details: Mapped[dict[str, Any]]
    judge_cost_usd: Mapped[float | None]
    cached: Mapped[bool]


class JudgeCacheRow(Base):
    """A judge reply, keyed by everything that influenced it."""

    __tablename__ = "judge_cache"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    response: Mapped[dict[str, Any]]
    input_tokens: Mapped[int]
    output_tokens: Mapped[int]
    created_at: Mapped[datetime]


class JudgeCheckRow(Base):
    """One comparison of the judge with human labels."""

    __tablename__ = "judge_checks"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime]
    judge_model: Mapped[str]
    judge_prompt_version: Mapped[str]
    labels_hash: Mapped[str]
    n: Mapped[int]
    accuracy: Mapped[float]
    kappa: Mapped[float | None]
    details: Mapped[dict[str, Any]]
