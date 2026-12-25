"""Semantic similarity between the answer and the reference answer, without an LLM."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from threading import Lock

from ragprobe.errors import ConfigError
from ragprobe.models import TargetResponse, TestItem
from ragprobe.storage.records import ScoreRecord

# Trained on 50+ languages, including Arabic and Hebrew.
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


class SimilarityMetric:
    """Cosine similarity of sentence embeddings, clipped to 0-1.

    A cheap secondary signal. It cannot tell "opens at 9" from "opens at 10", so it
    is no substitute for correctness.
    """

    names = ("semantic_similarity",)

    def __init__(self, embed: Embedder | None = None) -> None:
        self._embed = embed or load_embedder()
        self._lock = Lock()

    def score(self, item: TestItem, response: TargetResponse) -> list[ScoreRecord]:
        """Compare one answer with its reference."""
        with self._lock:
            answer, reference = self._embed([response.answer, item.reference_answer])
        value = min(1.0, max(0.0, _cosine(answer, reference)))
        return [ScoreRecord(metric="semantic_similarity", value=value)]


def load_embedder() -> Embedder:
    """Load the multilingual model. Requires the ``semantic`` extra."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ConfigError(
            "semantic_similarity needs an extra package: pip install 'ragprobe[semantic]'"
        ) from exc
    model = SentenceTransformer(MODEL_NAME)
    return lambda texts: model.encode(list(texts), show_progress_bar=False).tolist()


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    norm = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right, strict=True)) / norm if norm else 0.0
