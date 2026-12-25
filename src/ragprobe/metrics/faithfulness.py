"""Faithfulness: the share of an answer's claims supported by the retrieved contexts."""

from __future__ import annotations

from ragprobe.judge.base import Judge
from ragprobe.judge.prompts import FAITHFULNESS, FaithfulnessVerdict, faithfulness_input
from ragprobe.models import TargetResponse, TestItem
from ragprobe.storage.records import MetricStatus, ScoreRecord


class FaithfulnessMetric:
    """Splits the answer into claims and checks each one against the contexts.

    This measures grounding, not truth: a wrong answer copied from a retrieved
    passage is faithful, and a correct one from the model's memory is not.
    """

    names = ("faithfulness",)

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    def score(self, item: TestItem, response: TargetResponse) -> list[ScoreRecord]:
        """Ask the judge for claims and verdicts in one call."""
        contexts = [context.text for context in response.contexts]
        reply = self.judge.ask(
            FAITHFULNESS,
            faithfulness_input(item.question, response.answer, contexts),
            FaithfulnessVerdict,
        )
        claims = reply.verdict.claims
        score = ScoreRecord(
            metric="faithfulness", judge_cost_usd=reply.cost_usd, cached=reply.cached
        )
        if not claims:
            score.status = MetricStatus.NOT_APPLICABLE
            score.reason = "the answer makes no factual claims"
            return [score]
        supported = sum(claim.supported for claim in claims)
        score.value = supported / len(claims)
        score.reason = f"{supported} of {len(claims)} claims supported"
        score.details = {"claims": [claim.model_dump() for claim in claims]}
        return [score]
