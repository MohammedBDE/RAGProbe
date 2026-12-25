"""Terminal output."""

from __future__ import annotations

from collections.abc import Sequence

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ragprobe.compare import Comparison
from ragprobe.formatting import NOT_GRADED, format_metric
from ragprobe.gate import GateResult
from ragprobe.judge.reliability import Agreement, ReliabilityReport
from ragprobe.metrics.aggregate import (
    MetricSummary,
    failure_reasons,
    summarize,
    summarize_by_language,
    summarize_by_tag,
)
from ragprobe.storage import RunData, RunInfo

_COLORS = {"improved": "green", "regressed": "red", "unchanged": "dim", "unknown": "yellow"}
_MAX_CHANGES = 15


def print_run(console: Console, data: RunData) -> None:
    """Print a run's metrics, overall and per language and tag."""
    overall = summarize(data.results)
    languages = summarize_by_language(data.results)
    table = Table(title=f"{escape(data.run.target_name)}  {data.run.id}")
    table.add_column("metric")
    table.add_column("all", justify="right")
    for language in languages:
        table.add_column(language, justify="right")
    for name, metric in overall.items():
        cells = [_cell(name, summary.get(name)) for summary in languages.values()]
        table.add_row(name, _cell(name, metric), *cells)
    console.print(table)

    by_tag = summarize_by_tag(data.results)
    if by_tag:
        names = [name for name in overall if not name.endswith(("_ms", "_usd"))]
        tags = Table(title="By tag")
        tags.add_column("tag")
        for name in names:
            tags.add_column(name, justify="right", overflow="fold")
        for tag, summary in by_tag.items():
            tags.add_row(escape(tag), *(_cell(name, summary.get(name)) for name in names))
        console.print(tags)

    failed = sum(bool(failure_reasons(result)) for result in data.results)
    console.print("(n) is the number of questions behind a value.")
    console.print(f"{failed} of {len(data.results)} questions failed at least one check.")
    if data.run.judge_model is None:
        console.print(f"[yellow]{NOT_GRADED}[/]")
    if unscored := sum(metric.errors for metric in overall.values()):
        console.print(f"[yellow]{unscored} scores could not be computed.[/] See the report.")
    if unreviewed := sum(r.review_status == "needs_review" for r in data.results):
        console.print(f"[yellow]{unreviewed} test items have not been reviewed by a person.[/]")
    costs = [s.judge_cost_usd for r in data.results for s in r.scores if s.judge_cost_usd]
    if costs:
        console.print(f"Judge cost of this run: about ${sum(costs):.4f}")


def print_summary(console: Console, rows: Sequence[tuple[str, RunData | None, str | None]]) -> None:
    """Print one line per target."""
    names = ("correctness", "faithfulness", "citation_accuracy", "mrr", "error_rate")
    table = Table(title="Summary")
    for column in ("target", "status", *names, "run"):
        table.add_column(column)
    for label, data, error in rows:
        if data is None:
            table.add_row(escape(label), "[red]failed[/]", *["-"] * len(names), escape(error or ""))
            continue
        summary = summarize(data.results)
        cells = [_cell(name, summary.get(name)) for name in names]
        color = "green" if data.run.status == "completed" else "red"
        status = f"[{color}]{data.run.status}[/]"
        table.add_row(escape(data.run.target_name), status, *cells, data.run.id)
    console.print(table)


def print_runs(console: Console, runs: Sequence[RunInfo]) -> None:
    """Print stored runs."""
    if not runs:
        console.print("No runs yet. Start one with: ragprobe run --target configs/demo.yaml")
        return
    table = Table()
    for column in ("run", "target", "status", "judge", "test set"):
        table.add_column(column)
    for info in runs:
        table.add_row(
            info.id,
            escape(info.target_name),
            info.status,
            info.judge_model or "-",
            escape(info.testset_path),
        )
    console.print(table)


def print_comparison(console: Console, comparison: Comparison) -> None:
    """Print metric deltas and the questions that changed."""
    for warning in comparison.warnings:
        console.print(f"[yellow]Warning:[/] {escape(warning)}")
    table = Table(title=f"{comparison.shared_questions} shared questions")
    for column in ("metric", "baseline", "candidate", "change", "n", "verdict"):
        table.add_column(column, justify="left" if column in ("metric", "verdict") else "right")
    for item in comparison.metrics:
        color = _COLORS[item.verdict]
        table.add_row(
            item.metric,
            format_metric(item.metric, item.baseline.value),
            format_metric(item.metric, item.candidate.value),
            format_metric(item.metric, item.delta, signed=True),
            str(min(item.baseline.n, item.candidate.n)),
            f"[{color}]{item.verdict}[/]",
        )
    console.print(table)
    if not comparison.questions:
        console.print("No question changed its score.")
        return
    changes = Table(title="Changed questions, biggest drop first")
    for column in ("id", "lang", "metric", "baseline", "candidate"):
        changes.add_column(column)
    for change in comparison.questions[:_MAX_CHANGES]:
        color = "red" if change.delta < 0 else "green"
        changes.add_row(
            escape(change.question_id),
            change.language,
            change.metric,
            f"{change.baseline:.3f}",
            f"[{color}]{change.candidate:.3f}[/]",
        )
    console.print(changes)
    if (hidden := len(comparison.questions) - _MAX_CHANGES) > 0:
        console.print(f"... and {hidden} more. The dashboard shows all of them.")


def print_gate(console: Console, result: GateResult) -> None:
    """Print every check and the verdict."""
    for warning in result.warnings:
        console.print(f"[yellow]Warning:[/] {escape(warning)}")
    for check in result.checks:
        mark = "[green]PASS[/]" if check.passed else "[red]FAIL[/]"
        console.print(f"{mark}  {escape(check.metric)}: {escape(check.message)}")
    console.print("[bold green]Gate passed[/]" if result.passed else "[bold red]Gate failed[/]")


def print_reliability(console: Console, report: ReliabilityReport) -> None:
    """Print judge agreement with human labels."""
    table = Table(title=f"{escape(report.judge_model)} ({report.prompt_version}) vs human labels")
    for column in ("labels", "n", "accuracy", "Cohen's kappa", "95% interval"):
        table.add_column(column)
    rows = {"three levels": report.three_level, "correct or not": report.correct_or_not}
    rows |= {f"three levels, {name}": value for name, value in report.by_language.items()}
    for name, value in rows.items():
        table.add_row(name, str(value.n), f"{value.accuracy:.3f}", *_kappa_cells(value))
    console.print(table)

    confusion = Table(title="Human label (rows) vs judge (columns)")
    confusion.add_column("")
    for label in report.confusion:
        confusion.add_column(label, justify="right")
    for label, counts in report.confusion.items():
        confusion.add_row(label, *(str(count) for count in counts.values()))
    console.print(confusion)

    for item in report.disagreements:
        console.print(
            f"{escape(item.id)}: human {item.human}, judge {item.judge}. {escape(item.reason)}"
        )
    if report.judge_errors:
        console.print(f"[yellow]{report.judge_errors} answers got no verdict and are left out.[/]")
    if report.three_level.n < 30:
        console.print("[yellow]Fewer than 30 labels: treat these numbers as anecdotal.[/]")


def _kappa_cells(value: Agreement) -> tuple[str, str]:
    kappa = "undefined" if value.kappa is None else f"{value.kappa:.3f}"
    if value.kappa_low is None or value.kappa_high is None:
        return kappa, "-"
    return kappa, f"{value.kappa_low:.3f} to {value.kappa_high:.3f}"


def _cell(name: str, metric: MetricSummary | None) -> str:
    if metric is None or metric.value is None:
        return "-"
    return f"{format_metric(name, metric.value)} ({metric.n})"
