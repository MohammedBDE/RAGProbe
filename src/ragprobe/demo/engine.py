"""Retrieval and answer extraction for the demo app.

There is no language model here. The app ranks passages with BM25 and returns the
sentence that best matches the question, so it is deterministic, free and imperfect:
exactly what is needed to see an evaluation catch real mistakes.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ragprobe.textnorm import detect_language, normalize

DOCS_DIR = Path(__file__).parent / "docs"
PAGE_BREAK = "\f"
_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")
_K1, _B = 1.5, 0.75
_DECLINED = {
    "ar": "لم أجد الإجابة في الوثائق.",
    "he": "לא מצאתי את התשובה במסמכים.",
    "en": "I could not find the answer in the documents.",
}


@dataclass(frozen=True)
class Passage:
    """A group of consecutive sentences from one page."""

    source: str
    page: int
    sentences: tuple[str, ...]

    @property
    def text(self) -> str:
        """The passage as running text."""
        return " ".join(self.sentences)


class DemoRag:
    """BM25 retrieval over word prefixes plus extractive answers."""

    def __init__(self, sentences_per_chunk: int = 2, top_k: int = 5, min_overlap: int = 2) -> None:
        self.top_k = top_k
        self.min_overlap = min_overlap
        self.passages = _load_passages(DOCS_DIR, sentences_per_chunk)
        self._terms = [Counter(_terms(passage.text)) for passage in self.passages]
        self._average = sum(sum(c.values()) for c in self._terms) / len(self._terms)
        self._frequency = Counter(term for counter in self._terms for term in counter)

    def ask(self, question: str) -> dict[str, Any]:
        """Answer in the RAGProbe response format."""
        terms = set(_terms(question))
        ranked = sorted(
            ((self._score(terms, i), i) for i in range(len(self.passages))),
            key=lambda pair: (-pair[0], pair[1]),
        )
        passages = [self.passages[i] for score, i in ranked[: self.top_k] if score > 0]
        contexts = [{"text": p.text, "source": p.source, "page": p.page} for p in passages]

        best_overlap, answer, origin = 0, "", None
        for passage in passages:
            for sentence in passage.sentences:
                overlap = len(terms & set(_terms(sentence)))
                if overlap > best_overlap:
                    best_overlap, answer, origin = overlap, sentence, passage
        if origin is None or best_overlap < self.min_overlap:
            return {
                "answer": _DECLINED[detect_language(question)],
                "contexts": contexts,
                "citations": [],
            }
        citation = {"quote": answer, "source": origin.source, "page": origin.page}
        return {"answer": answer, "contexts": contexts, "citations": [citation]}

    def _score(self, terms: set[str], index: int) -> float:
        counts = self._terms[index]
        length = sum(counts.values()) / self._average
        score = 0.0
        for term in terms:
            if count := counts[term]:
                frequency = self._frequency[term]
                idf = math.log(1 + (len(self.passages) - frequency + 0.5) / (frequency + 0.5))
                score += idf * count * (_K1 + 1) / (count + _K1 * (1 - _B + _B * length))
        return score


@lru_cache(maxsize=1)
def _default_rag() -> DemoRag:
    return DemoRag(
        sentences_per_chunk=int(os.environ.get("DEMO_SENTENCES_PER_CHUNK", "2")),
        top_k=int(os.environ.get("DEMO_TOP_K", "5")),
    )


def ask(question: str) -> dict[str, Any]:
    """Entry point for the ``python`` adapter."""
    return _default_rag().ask(question)


def _load_passages(docs_dir: Path, size: int) -> list[Passage]:
    passages = []
    for path in sorted(docs_dir.glob("*.txt")):
        pages = path.read_text(encoding="utf-8").split(PAGE_BREAK)
        for number, page in enumerate(pages, start=1):
            sentences = [s for s in _SENTENCE_END.split(" ".join(page.split())) if s]
            passages.extend(
                Passage(path.name, number, tuple(sentences[i : i + size]))
                for i in range(0, len(sentences), size)
            )
    return passages


def _terms(text: str) -> list[str]:
    """Crude stemming: keep the first five letters of each word longer than two letters."""
    return [word[:5] for word in normalize(text).split() if len(word) > 2 or word.isdigit()]
