"""Running a test set against a target and scoring the answers."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from ragprobe import __version__
from ragprobe.adapters import Adapter, create_adapter, parse_response
from ragprobe.config import ExecutionConfig, LoadedTarget, TargetConfig
from ragprobe.documents import DocumentStore
from ragprobe.errors import AdapterError, RagProbeError
from ragprobe.judge.base import Judge
from ragprobe.judge.prompts import JUDGE_PROMPT_VERSION
from ragprobe.launch import TargetProcess
from ragprobe.metrics.base import Metric
from ragprobe.metrics.citation import CitationMetric
from ragprobe.metrics.correctness import CorrectnessMetric
from ragprobe.metrics.faithfulness import FaithfulnessMetric
from ragprobe.metrics.retrieval import RetrievalMetric
from ragprobe.metrics.similarity import SimilarityMetric
from ragprobe.models import TargetResponse, TestItem
from ragprobe.storage import (
    MetricStatus,
    ResultRecord,
    ResultStatus,
    RunData,
    RunInfo,
    RunStatus,
    ScoreRecord,
    Storage,
)
from ragprobe.testset import load_testset, testset_hash

Progress = Callable[[str, int, int], None]
T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class RunOptions:
    """Choices made for one run rather than in the target config."""

    reviewed_only: bool = False
    git_commit: str | None = None


@dataclass(frozen=True)
class Answered:
    """A test item with the stored record and, if the target answered, its response."""

    item: TestItem
    record: ResultRecord
    response: TargetResponse | None


def run_evaluation(
    target: LoadedTarget,
    testset_path: Path,
    storage: Storage,
    judge: Judge | None = None,
    options: RunOptions | None = None,
    progress: Progress | None = None,
) -> RunData:
    """Ask every question, score the answers and store everything.

    Problems that would waste a run (bad test set, missing documents, unusable judge) are
    found before the target starts. Answers are stored as they arrive, so an interrupted
    run keeps what it has. The target is stopped before scoring begins.
    """
    options = options or RunOptions()
    report = progress or (lambda stage, done, total: None)
    config = target.config
    items = load_testset(testset_path, reviewed_only=options.reviewed_only)
    metrics, judge_metrics = build_metrics(config, judge)
    if judge is not None:
        judge.check()

    run_id = storage.new_run_id(config.name)
    run_dir = storage.run_dir(run_id)
    run_dir.mkdir(parents=True)
    storage.create_run(
        RunInfo(
            id=run_id,
            target_name=config.name,
            status=RunStatus.RUNNING,
            started_at=datetime.now(UTC),
            testset_path=testset_path.as_posix(),
            testset_hash=testset_hash(items),
            config_snapshot=_snapshot(target, judge),
            git_commit=options.git_commit or _optional_str(config.metadata.get("git_commit")),
            ragprobe_version=__version__,
            judge_model=judge.model if judge else None,
            judge_prompt_version=JUDGE_PROMPT_VERSION if judge else None,
            reviewed_only=options.reviewed_only,
            artifacts_dir=run_dir.as_posix(),
        )
    )
    try:
        answered = _ask_all(config, items, storage, run_id, run_dir, report)
        scorable = [entry for entry in answered if entry.response is not None]
        _score_all(metrics, scorable, 1, storage, run_id, "metrics", report)
        if judge is not None:
            _score_all(judge_metrics, scorable, judge.concurrency, storage, run_id, "judge", report)
    except KeyboardInterrupt:
        storage.finish_run(run_id, RunStatus.INTERRUPTED, "interrupted by the user")
        raise
    except BaseException as exc:
        storage.finish_run(run_id, RunStatus.FAILED, f"{type(exc).__name__}: {exc}")
        raise

    if scorable:
        storage.finish_run(run_id, RunStatus.COMPLETED)
    else:
        first_error = answered[0].record.error
        storage.finish_run(
            run_id, RunStatus.FAILED, f"The target answered no question. First error: {first_error}"
        )
    return storage.load_run(run_id)


def build_metrics(config: TargetConfig, judge: Judge | None) -> tuple[list[Metric], list[Metric]]:
    """Return the metrics that run locally and those that call the judge."""
    documents = None
    if config.docs_dir:
        documents = DocumentStore(Path(config.docs_dir))
        documents.load()
    local: list[Metric] = [RetrievalMetric(config.k), CitationMetric(documents)]
    if config.semantic_similarity:
        local.append(SimilarityMetric())
    if judge is None:
        return local, []
    return local, [CorrectnessMetric(judge), FaithfulnessMetric(judge)]


def ask_with_retries(
    adapter: Adapter,
    question: str,
    execution: ExecutionConfig,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Any, TargetResponse, float, int]:
    """Ask one question, retrying transient failures with exponential backoff.

    Returns the raw output, the parsed response, the latency in milliseconds of the
    successful attempt only, and the number of attempts.
    """
    attempt = 1
    while True:
        started = time.perf_counter()
        try:
            raw = adapter.ask(question)
            latency_ms = (time.perf_counter() - started) * 1000
            return raw, parse_response(raw), latency_ms, attempt
        except AdapterError as exc:
            if not exc.retryable or attempt > execution.retries:
                exc.attempts = attempt
                raise
        sleep(execution.backoff * 2 ** (attempt - 1) * random.uniform(0.75, 1.25))
        attempt += 1


def _ask_all(
    config: TargetConfig,
    items: Sequence[TestItem],
    storage: Storage,
    run_id: str,
    run_dir: Path,
    report: Progress,
) -> list[Answered]:
    process: AbstractContextManager[Any] = (
        TargetProcess(config.launch, run_dir) if config.launch else nullcontext()
    )
    answered: list[Answered] = []
    if config.launch:
        report("starting the app", 0, 1)
    with process, (run_dir / "raw.jsonl").open("w", encoding="utf-8", newline="\n") as raw_file:
        adapter = create_adapter(config.adapter)
        try:
            for entry in _parallel(
                lambda item: _ask_one(adapter, item, config), items, config.execution.concurrency
            ):
                storage.add_result(run_id, entry.record)
                line = {
                    "question_id": entry.item.id,
                    "output": entry.record.raw_output,
                    "error": entry.record.error,
                }
                raw_file.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
                answered.append(entry)
                report("questions", len(answered), len(items))
        finally:
            adapter.close()
    return answered


def _ask_one(adapter: Adapter, item: TestItem, config: TargetConfig) -> Answered:
    record = ResultRecord(
        question_id=item.id,
        question=item.question,
        reference_answer=item.reference_answer,
        reference_sources=item.reference_sources,
        language=item.language,
        tags=item.tags,
        review_status=item.status,
        status=ResultStatus.OK,
    )
    try:
        raw, response, latency_ms, attempts = ask_with_retries(
            adapter, item.question, config.execution
        )
    except AdapterError as exc:
        record.status = ResultStatus.ERROR
        record.error = str(exc)
        record.attempts = exc.attempts
        return Answered(item, record, None)

    record.raw_output = json.loads(json.dumps(raw, default=str))
    record.answer = response.answer
    record.contexts = response.contexts
    record.citations = response.citations
    record.latency_ms = latency_ms
    record.attempts = attempts
    if usage := response.usage:
        record.input_tokens = usage.input_tokens
        record.output_tokens = usage.output_tokens
        record.cost_usd = usage.cost_usd
        has_tokens = usage.input_tokens is not None and usage.output_tokens is not None
        if record.cost_usd is None and config.pricing and has_tokens:
            record.cost_usd = config.pricing.cost(usage.input_tokens, usage.output_tokens)
    return Answered(item, record, response)


def _score_all(
    metrics: Sequence[Metric],
    answered: Sequence[Answered],
    workers: int,
    storage: Storage,
    run_id: str,
    stage: str,
    report: Progress,
) -> None:
    jobs = [(metric, entry) for entry in answered for metric in metrics]

    def score(job: tuple[Metric, Answered]) -> tuple[str, list[ScoreRecord]]:
        metric, entry = job
        assert entry.response is not None
        try:
            return entry.item.id, metric.score(entry.item, entry.response)
        except RagProbeError as exc:
            return entry.item.id, [
                ScoreRecord(metric=name, status=MetricStatus.ERROR, reason=str(exc))
                for name in metric.names
            ]

    for done, (question_id, scores) in enumerate(_parallel(score, jobs, workers), start=1):
        storage.add_scores(run_id, question_id, scores)
        report(stage, done, len(jobs))


def _parallel(function: Callable[[T], R], inputs: Sequence[T], workers: int) -> Iterable[R]:
    """Yield results as they complete. Pending work is dropped if the consumer stops."""
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending = {pool.submit(function, value) for value in inputs}
        while pending:
            # Waiting without a timeout would block Ctrl+C on Windows.
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _snapshot(target: LoadedTarget, judge: Judge | None) -> dict[str, Any]:
    """The config as written, plus the settings that applied after defaults."""
    config = target.config
    effective: dict[str, Any] = {"k": config.k, "execution": config.execution.model_dump()}
    if judge is not None:
        effective["judge"] = {"model": judge.model, "settings": judge.provider.settings}
    return {**target.snapshot, "effective": effective}


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)
