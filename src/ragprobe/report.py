"""Static HTML reports."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, PackageLoader

from ragprobe.formatting import NOT_GRADED, format_metric
from ragprobe.metrics.aggregate import (
    failure_reasons,
    summarize,
    summarize_by_language,
    summarize_by_tag,
)
from ragprobe.storage import RunData


def render_report(data: RunData) -> str:
    """Render a run as one self-contained HTML page."""
    environment = Environment(
        loader=PackageLoader("ragprobe"), autoescape=True, trim_blocks=True, lstrip_blocks=True
    )
    environment.filters["metric"] = format_metric
    overall = summarize(data.results)
    questions = [(result, failure_reasons(result)) for result in data.results]
    questions.sort(key=lambda pair: not pair[1])  # failures first, otherwise stable
    return environment.get_template("report.html.j2").render(
        run=data.run,
        not_graded=None if data.run.judge_model else NOT_GRADED,
        overall=overall,
        breakdowns=[
            ("Language", summarize_by_language(data.results)),
            ("Tag", summarize_by_tag(data.results)),
        ],
        questions=questions,
        failed=sum(bool(reasons) for _, reasons in questions),
        unreviewed=sum(r.review_status == "needs_review" for r in data.results),
    )


def write_report(data: RunData, path: Path) -> None:
    """Render a run and save it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(data), encoding="utf-8", newline="\n")
