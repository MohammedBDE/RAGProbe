"""Drafting a test set from documents with an LLM."""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragprobe.documents import Page, read_pages
from ragprobe.errors import ConfigError, JudgeError
from ragprobe.judge.base import Judge
from ragprobe.judge.prompts import GENERATION, GeneratedQuestions, generation_input
from ragprobe.models import ReviewStatus, SourceRef, TestItem
from ragprobe.textnorm import detect_language

MIN_PAGE_CHARACTERS = 100


def generate_testset(
    docs_dir: Path,
    judge: Judge,
    *,
    per_page: int = 2,
    max_pages: int = 20,
    warn: Callable[[str], None] = lambda message: None,
) -> list[TestItem]:
    """Draft questions from pages spread evenly over the documents.

    Every item is marked ``needs_review``: the questions, answers and page references
    come from a model and have to be checked by a person before they mean anything.
    """
    pages = [p for p in read_pages(docs_dir) if len(p.text.strip()) >= MIN_PAGE_CHARACTERS]
    if not pages:
        raise ConfigError(
            f"No page in {docs_dir} has enough text. Scanned PDFs need OCR before RAGProbe "
            "can read them."
        )
    chosen = _spread(pages, max_pages)

    def draft(page: Page) -> GeneratedQuestions | JudgeError:
        try:
            user = generation_input(page.source, page.text, per_page)
            return judge.ask(GENERATION, user, GeneratedQuestions).verdict
        except JudgeError as exc:
            return exc

    with ThreadPoolExecutor(judge.concurrency) as pool:
        drafts = list(pool.map(draft, chosen))

    items = []
    for page, result in zip(chosen, drafts, strict=True):
        if isinstance(result, JudgeError):
            warn(f"Skipped {page.source} page {page.number}: {result}")
            continue
        slug = re.sub(r"[^\w]+", "-", Path(page.source).stem.lower()).strip("-")
        for question in result.questions[:per_page]:
            if not question.question.strip():
                continue
            items.append(
                TestItem(
                    id=f"{slug}-p{page.number}-{len(items) + 1:03d}",
                    question=question.question.strip(),
                    reference_answer=question.answer.strip(),
                    reference_sources=[SourceRef(source=page.source, page=page.number)],
                    language=detect_language(question.question),
                    tags=["generated"],
                    status=ReviewStatus.NEEDS_REVIEW,
                )
            )
    if not items:
        raise JudgeError("The model drafted no questions")
    return items


def _spread(pages: list[Page], limit: int) -> list[Page]:
    if len(pages) <= limit:
        return pages
    return [pages[index * len(pages) // limit] for index in range(limit)]
