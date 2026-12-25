"""Measuring how far the correctness judge agrees with human labels."""

from __future__ import annotations

import csv
import hashlib
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from ragprobe.errors import ConfigError, JudgeError
from ragprobe.judge.base import Judge
from ragprobe.judge.prompts import CORRECTNESS, CorrectnessVerdict, correctness_input
from ragprobe.storage import RunData, Storage

LABELS = ("incorrect", "partially_correct", "correct")
COLUMNS = ("id", "language", "question", "reference_answer", "answer", "human_label")
_ALIASES = {
    "0": "incorrect",
    "0.0": "incorrect",
    "0.5": "partially_correct",
    "partial": "partially_correct",
    "partially correct": "partially_correct",
    "1": "correct",
    "1.0": "correct",
}
_REQUIRED = {"id", "question", "reference_answer", "answer", "human_label"}
_BOOTSTRAP_SAMPLES = 2000


class LabeledAnswer(BaseModel):
    """An answer graded by a person."""

    id: str
    language: str
    question: str
    reference_answer: str
    answer: str
    human_label: str


class Agreement(BaseModel):
    """Agreement between two raters. Kappa is None when it is undefined."""

    n: int
    accuracy: float
    kappa: float | None
    kappa_low: float | None
    kappa_high: float | None


class Disagreement(BaseModel):
    """An answer the judge and the person graded differently."""

    id: str
    human: str
    judge: str
    reason: str


class ReliabilityReport(BaseModel):
    """The outcome of a judge check."""

    judge_model: str
    prompt_version: str
    three_level: Agreement
    correct_or_not: Agreement
    confusion: dict[str, dict[str, int]]
    by_language: dict[str, Agreement]
    disagreements: list[Disagreement]
    judge_errors: int


def load_labels(path: Path) -> list[LabeledAnswer]:
    """Read a CSV of human labels: incorrect / partially_correct / correct, or 0 / 0.5 / 1."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            missing = _REQUIRED - set(reader.fieldnames or [])
            if missing:
                raise ConfigError(f"{path} lacks the columns: {', '.join(sorted(missing))}")
            rows = list(reader)
    except FileNotFoundError as exc:
        raise ConfigError(f"Labels file not found: {path}") from exc
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}. Save it as UTF-8 CSV.") from exc
    if not rows:
        raise ConfigError(f"{path} has no rows")

    labels = []
    for number, row in enumerate(rows, start=1):
        raw = (row["human_label"] or "").strip().lower()
        label = _ALIASES.get(raw, raw)
        if label not in LABELS:
            raise ConfigError(
                f"{path}, row {number} (id {row['id']}): human_label is '{raw}'. "
                f"Use one of: {', '.join(LABELS)}"
            )
        values = {name: row.get(name) or "" for name in COLUMNS}
        labels.append(LabeledAnswer(**{**values, "human_label": label}))
    return labels


def write_label_template(data: RunData, path: Path) -> int:
    """Write a run's answers with an empty ``human_label`` column. Returns the row count.

    Judge scores are left out on purpose, so they cannot influence the person labeling.
    """
    rows = [result for result in data.results if result.answer is not None]
    if not rows:
        raise ConfigError(f"Run {data.run.id} has no answers to label")
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig lets Excel show Arabic and Hebrew correctly.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for result in rows:
            writer.writerow(
                [
                    result.question_id,
                    result.language.value,
                    result.question,
                    result.reference_answer,
                    result.answer,
                    "",
                ]
            )
    return len(rows)


def check_judge(
    labels: Sequence[LabeledAnswer], judge: Judge, storage: Storage
) -> ReliabilityReport:
    """Grade every labeled answer with the judge, compare, and store the outcome."""

    def grade(row: LabeledAnswer) -> CorrectnessVerdict | None:
        user = correctness_input(row.question, row.reference_answer, row.answer)
        try:
            return judge.ask(CORRECTNESS, user, CorrectnessVerdict).verdict
        except JudgeError:
            return None

    with ThreadPoolExecutor(judge.concurrency) as pool:
        verdicts = list(pool.map(grade, labels))
    graded = [(row, v) for row, v in zip(labels, verdicts, strict=True) if v is not None]
    if not graded:
        raise JudgeError("The judge failed on every labeled answer")

    human = [row.human_label for row, _ in graded]
    machine = [verdict.verdict for _, verdict in graded]
    by_language: dict[str, Agreement] = {}
    for language in sorted({row.language for row, _ in graded if row.language}):
        chosen = [i for i, (row, _) in enumerate(graded) if row.language == language]
        by_language[language] = agreement([human[i] for i in chosen], [machine[i] for i in chosen])

    report = ReliabilityReport(
        judge_model=judge.model,
        prompt_version=CORRECTNESS.version,
        three_level=agreement(human, machine),
        correct_or_not=agreement(
            [str(label == "correct") for label in human],
            [str(label == "correct") for label in machine],
        ),
        confusion={
            h: {m: sum(pair == (h, m) for pair in zip(human, machine, strict=True)) for m in LABELS}
            for h in LABELS
        },
        by_language=by_language,
        disagreements=[
            Disagreement(id=row.id, human=row.human_label, judge=v.verdict, reason=v.reason)
            for row, v in graded
            if row.human_label != v.verdict
        ],
        judge_errors=len(labels) - len(graded),
    )
    content = "\n".join(row.model_dump_json() for row in labels)
    storage.add_judge_check(
        judge_model=judge.model,
        judge_prompt_version=CORRECTNESS.version,
        labels_hash=hashlib.sha256(content.encode()).hexdigest()[:16],
        n=report.three_level.n,
        accuracy=report.three_level.accuracy,
        kappa=report.three_level.kappa,
        details=report.model_dump(mode="json"),
    )
    return report


def agreement(first: Sequence[str], second: Sequence[str]) -> Agreement:
    """Accuracy and Cohen's kappa with a 95% bootstrap interval for kappa."""
    matches = sum(a == b for a, b in zip(first, second, strict=True))
    low, high = _bootstrap_interval(first, second)
    return Agreement(
        n=len(first),
        accuracy=matches / len(first),
        kappa=cohens_kappa(first, second),
        kappa_low=low,
        kappa_high=high,
    )


def cohens_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Agreement corrected for chance; None if both raters always give the same one label."""
    n = len(first)
    if n == 0 or n != len(second):
        raise ValueError("kappa needs two non-empty sequences of equal length")
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    expected = sum(
        (first.count(label) / n) * (second.count(label) / n) for label in {*first, *second}
    )
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def _bootstrap_interval(
    first: Sequence[str], second: Sequence[str]
) -> tuple[float | None, float | None]:
    generator = random.Random(0)  # fixed seed: the same labels give the same interval
    pairs = list(zip(first, second, strict=True))
    kappas = []
    for _ in range(_BOOTSTRAP_SAMPLES):
        sample = generator.choices(pairs, k=len(pairs))
        kappa = cohens_kappa([a for a, _ in sample], [b for _, b in sample])
        if kappa is not None:
            kappas.append(kappa)
    if len(kappas) < _BOOTSTRAP_SAMPLES / 2:
        return None, None
    kappas.sort()
    return kappas[int(0.025 * len(kappas))], kappas[int(0.975 * len(kappas)) - 1]
