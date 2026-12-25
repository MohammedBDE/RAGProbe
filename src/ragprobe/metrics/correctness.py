"""Answer correctness, graded by an LLM against the reference answer."""

from __future__ import annotations

from ragprobe.judge.base import Judge
from ragprobe.judge.prompts import CORRECTNESS, CorrectnessVerdict, correctness_input
from ragprobe.models import TargetResponse, TestItem
from ragprobe.storage.records import ScoreRecord

VERDICT_SCORES = {"incorrect": 0.0, "partially_correct": 0.5, "correct": 1.0}


class CorrectnessMetric:
    """Scores 0, 0.5 or 1. Three fixed levels are what human labels can be compared with."""

    names = ("correctness",)

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    def score(self, item: TestItem, response: TargetResponse) -> list[ScoreRecord]:
        """Ask the judge to compare the answer with the reference answer."""
        reply = self.judge.ask(
            CORRECTNESS,
            correctness_input(item.question, item.reference_answer, response.answer),
            CorrectnessVerdict,
        )
        return [
            ScoreRecord(
                metric="correctness",
                value=VERDICT_SCORES[reply.verdict.verdict],
                reason=reply.verdict.reason,
                judge_cost_usd=reply.cost_usd,
                cached=reply.cached,
            )
        ]
