"""Tables shown in the dashboard, kept free of Streamlit so they can be tested."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from ragprobe.compare import Comparison
from ragprobe.formatting import format_metric
from ragprobe.metrics.aggregate import Summary, failure_reasons, metric_order
from ragprobe.storage import ResultRecord, RunInfo


def runs_frame(runs: Sequence[RunInfo]) -> pd.DataFrame:
    """One row per run."""
    return pd.DataFrame(
        [
            {
                "run": info.id,
                "target": info.target_name,
                "status": info.status.value,
                "started (UTC)": info.started_at.strftime("%Y-%m-%d %H:%M"),
                "judge": info.judge_model or "not used",
                "test set": info.testset_path,
                "commit": info.git_commit or "",
            }
            for info in runs
        ]
    )


def filter_results(
    results: Sequence[ResultRecord],
    languages: Sequence[str] = (),
    tags: Sequence[str] = (),
    failed_only: bool = False,
) -> list[ResultRecord]:
    """Keep results that match every filter. An empty filter matches everything."""
    return [
        result
        for result in results
        if (not languages or result.language.value in languages)
        and (not tags or set(tags) & set(result.tags))
        and (not failed_only or failure_reasons(result))
    ]


def questions_frame(results: Sequence[ResultRecord]) -> pd.DataFrame:
    """One row per question, one column per metric."""
    names = sorted({s.metric for r in results for s in r.scores}, key=metric_order)
    rows = []
    for result in results:
        row: dict[str, object] = {
            "id": result.question_id,
            "result": "failed" if failure_reasons(result) else "passed",
            "language": result.language.value,
            "question": result.question,
        }
        for name in names:
            score = result.score(name)
            row[name] = score.value if score else None
        row["latency_ms"] = result.latency_ms and round(result.latency_ms, 1)
        row["tags"] = ", ".join(result.tags)
        rows.append(row)
    frame = pd.DataFrame(rows)
    numeric = [name for name in (*names, "latency_ms") if name in frame]
    frame[numeric] = frame[numeric].astype(float)
    return frame


def breakdown_frame(groups: dict[str, Summary], label: str) -> pd.DataFrame:
    """One row per language or tag, with the number of questions behind each value."""
    names = sorted({name for summary in groups.values() for name in summary}, key=metric_order)
    rows = []
    for group, summary in groups.items():
        row = {label: group}
        for name in names:
            metric = summary.get(name)
            known = metric is not None and metric.value is not None
            row[name] = f"{format_metric(name, metric.value)} (n={metric.n})" if known else "n/a"
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_frame(comparison: Comparison) -> pd.DataFrame:
    """One row per metric with both values and the change."""
    return pd.DataFrame(
        [
            {
                "metric": item.metric,
                "baseline": format_metric(item.metric, item.baseline.value),
                "candidate": format_metric(item.metric, item.candidate.value),
                "change": format_metric(item.metric, item.delta, signed=True),
                "verdict": item.verdict,
                "questions": min(item.baseline.n, item.candidate.n),
            }
            for item in comparison.metrics
        ]
    )


def changes_frame(comparison: Comparison) -> pd.DataFrame:
    """One row per changed score, biggest drop first."""
    return pd.DataFrame(
        [
            {
                "id": change.question_id,
                "language": change.language,
                "metric": change.metric,
                "baseline": change.baseline,
                "candidate": change.candidate,
                "change": change.delta,
                "question": change.question,
            }
            for change in comparison.questions
        ]
    )
