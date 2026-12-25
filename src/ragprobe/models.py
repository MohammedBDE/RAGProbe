"""Data exchanged between RAGProbe, the targets it tests and its test sets."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Language(StrEnum):
    """Languages RAGProbe reports on separately."""

    ARABIC = "ar"
    HEBREW = "he"
    ENGLISH = "en"


class ReviewStatus(StrEnum):
    """Whether a human has checked a test item."""

    REVIEWED = "reviewed"
    NEEDS_REVIEW = "needs_review"


class SourceRef(BaseModel):
    """A location in the document collection. Pages are 1-based."""

    source: str
    page: int | None = None


class Context(BaseModel):
    """One retrieved passage. Targets must return contexts best match first."""

    text: str
    source: str | None = None
    page: int | None = None


class Citation(BaseModel):
    """A quote the target claims to have taken from a source."""

    quote: str
    source: str | None = None
    page: int | None = None


class Usage(BaseModel):
    """Token usage reported by the target. Every field is optional."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)


class TargetResponse(BaseModel):
    """What a target returns for one question. Unknown fields are ignored."""

    answer: str
    contexts: list[Context] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    usage: Usage | None = None


class TestItem(BaseModel):
    """One question of a test set.

    An empty ``reference_sources`` list means the documents do not contain the
    answer, so the correct behaviour is to decline.
    """

    __test__ = False  # stop pytest from collecting this class
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str
    reference_sources: list[SourceRef] = Field(default_factory=list)
    language: Language
    tags: list[str] = Field(default_factory=list)
    status: ReviewStatus = ReviewStatus.NEEDS_REVIEW


JsonDict = dict[str, Any]
