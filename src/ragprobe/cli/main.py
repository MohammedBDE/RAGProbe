"""The ``ragprobe`` command.

Exit codes: 0 success, 1 the gate failed or a target could not be evaluated,
2 invalid input or configuration, 130 interrupted.
"""

from __future__ import annotations

import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskID, TextColumn

from ragprobe import __version__
from ragprobe.cli import tables
from ragprobe.compare import compare_runs
from ragprobe.config import JudgeConfig, LoadedTarget, load_target, read_yaml_mapping
from ragprobe.errors import ConfigError, RagProbeError
from ragprobe.exchange import export_run, load_run_reference
from ragprobe.gate import evaluate_gate, load_thresholds
from ragprobe.generate import generate_testset
from ragprobe.judge import create_judge
from ragprobe.judge.reliability import check_judge, load_labels, write_label_template
from ragprobe.report import write_report
from ragprobe.runner import RunOptions, run_evaluation
from ragprobe.storage import RunData, RunStatus, Storage
from ragprobe.testset import save_testset

app = typer.Typer(
    help="Evaluate RAG applications: measure quality, compare runs, gate pull requests.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # locals may hold credentials
)
console = Console()
errors = Console(stderr=True)

JudgeModel = Annotated[
    str | None, typer.Option("--judge-model", help="Override the judge model of the config.")
]
NoJudge = Annotated[
    bool, typer.Option("--no-judge", help="Skip correctness and faithfulness; needs no API key.")
]
ReviewedOnly = Annotated[
    bool, typer.Option("--reviewed-only", help="Use only items with status 'reviewed'.")
]
GitCommit = Annotated[
    str | None, typer.Option("--git-commit", help="Commit of the target, stored with the run.")
]


def _version(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    """Set up the environment shared by all commands."""
    load_dotenv(Path(".env"))
    for stream in (sys.stdout, sys.stderr):
        # Windows consoles default to a legacy encoding that cannot print Arabic.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # A stopped CI job or closed console must still shut the target down.
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _interrupt)


def _interrupt(signum: int, frame: object) -> NoReturn:
    raise KeyboardInterrupt


@contextmanager
def _session() -> Iterator[Storage]:
    """Open the storage and turn expected failures into one readable message."""
    storage = None
    try:
        storage = Storage()
        yield storage
    except RagProbeError as exc:
        errors.print(f"[bold red]Error:[/] {escape(str(exc))}")
        raise typer.Exit(2) from exc
    except KeyboardInterrupt as exc:
        errors.print("[yellow]Interrupted.[/] The target was stopped; partial results are kept.")
        raise typer.Exit(130) from exc
    finally:
        if storage is not None:
            storage.close()


@app.command()
def run(
    target: Annotated[Path, typer.Option(help="Target config (YAML).")],
    testset: Annotated[
        Path | None, typer.Option(help="Test set (JSONL). Default: 'testset' of the config.")
    ] = None,
    no_judge: NoJudge = False,
    judge_model: JudgeModel = None,
    reviewed_only: ReviewedOnly = False,
    git_commit: GitCommit = None,
    export: Annotated[
        Path | None, typer.Option(help="Also write the run to this JSON file.")
    ] = None,
) -> None:
    """Run a test set against one target."""
    with _session() as storage:
        options = RunOptions(reviewed_only=reviewed_only, git_commit=git_commit)
        data = _evaluate(load_target(target), testset, storage, no_judge, judge_model, options)
        tables.print_run(console, data)
        if export:
            export_run(data, export)
            console.print(f"Exported to {escape(str(export))}")
        if data.run.status is not RunStatus.COMPLETED:
            errors.print(f"[bold red]Run failed:[/] {escape(data.run.error or '')}")
            raise typer.Exit(1)


@app.command("run-all")
def run_all(
    configs: Annotated[Path, typer.Option(help="Folder with target configs.")] = Path("configs"),
    no_judge: NoJudge = False,
    judge_model: JudgeModel = None,
    reviewed_only: ReviewedOnly = False,
) -> None:
    """Run every target of a folder in sequence, using the test set named in each config."""
    with _session() as storage:
        paths = _target_paths(configs)
        rows: list[tuple[str, RunData | None, str | None]] = []
        for path in paths:
            console.rule(escape(path.name))
            try:
                options = RunOptions(reviewed_only=reviewed_only)
                data = _evaluate(load_target(path), None, storage, no_judge, judge_model, options)
                rows.append((path.stem, data, data.run.error))
            except RagProbeError as exc:  # one broken target must not hide the others
                errors.print(f"[bold red]Error:[/] {escape(str(exc))}")
                rows.append((path.stem, None, str(exc).splitlines()[0]))
        tables.print_summary(console, rows)
        if any(data is None or data.run.status is not RunStatus.COMPLETED for _, data, _ in rows):
            raise typer.Exit(1)


@app.command()
def runs(
    limit: Annotated[int, typer.Option(min=1, help="How many runs to show.")] = 20,
) -> None:
    """List stored runs, newest first."""
    with _session() as storage:
        tables.print_runs(console, storage.list_runs()[:limit])


@app.command()
def compare(
    run_a: Annotated[str, typer.Argument(help="Baseline: run id or exported JSON file.")],
    run_b: Annotated[str, typer.Argument(help="Candidate: run id or exported JSON file.")],
) -> None:
    """Show what changed from RUN_A to RUN_B."""
    with _session() as storage:
        comparison = compare_runs(
            load_run_reference(run_a, storage), load_run_reference(run_b, storage)
        )
        tables.print_comparison(console, comparison)


@app.command()
def gate(
    run_id: Annotated[str, typer.Option("--run", help="Run to check: id or exported JSON.")],
    baseline: Annotated[str, typer.Option(help="Run to compare with: id or exported JSON.")],
    thresholds: Annotated[Path, typer.Option(help="Allowed changes (YAML).")] = Path(
        "configs/thresholds.yaml"
    ),
) -> None:
    """Exit with code 1 when a metric is worse than the thresholds allow."""
    with _session() as storage:
        result = evaluate_gate(
            load_run_reference(baseline, storage),
            load_run_reference(run_id, storage),
            load_thresholds(thresholds),
        )
        tables.print_gate(console, result)
        if not result.passed:
            raise typer.Exit(1)


@app.command("generate-testset")
def generate_testset_command(
    docs: Annotated[Path, typer.Option(help="Folder with .pdf, .txt or .md files.")],
    out: Annotated[Path, typer.Option(help="Where to write the draft (JSONL).")],
    per_page: Annotated[int, typer.Option(min=1, max=10, help="Questions per page.")] = 2,
    max_pages: Annotated[int, typer.Option(min=1, help="Pages to sample.")] = 20,
    judge_model: JudgeModel = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Draft a test set from documents. Every item is marked needs_review."""
    with _session() as storage:
        if out.exists() and not force:
            raise ConfigError(f"{out} already exists. Use --force to overwrite it.")
        judge = create_judge(_judge_config(JudgeConfig(), judge_model), storage)
        judge.check()

        def warn(message: str) -> None:
            errors.print(f"[yellow]{escape(message)}[/]")

        items = generate_testset(docs, judge, per_page=per_page, max_pages=max_pages, warn=warn)
        save_testset(out, items)
        console.print(
            f"Wrote {len(items)} draft items to {escape(str(out))}. Check each one, fix it, and "
            "set its status to 'reviewed'."
        )


@app.command("label-template")
def label_template(
    run_id: Annotated[str, typer.Argument(help="Run id or exported JSON file.")],
    out: Annotated[Path, typer.Option(help="CSV to write.")] = Path("data/human_labels.csv"),
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write a run's answers to a CSV for a person to label, for judge-check."""
    with _session() as storage:
        if out.exists() and not force:
            raise ConfigError(f"{out} already exists. Use --force to overwrite it.")
        count = write_label_template(load_run_reference(run_id, storage), out)
        console.print(
            f"Wrote {count} answers to {escape(str(out))}. Fill in human_label with incorrect, "
            "partially_correct or correct."
        )


@app.command("judge-check")
def judge_check(
    labels: Annotated[Path, typer.Option(help="CSV with human labels.")],
    judge_model: JudgeModel = None,
) -> None:
    """Measure how often the correctness judge agrees with human labels."""
    with _session() as storage:
        rows = load_labels(labels)
        judge = create_judge(_judge_config(JudgeConfig(), judge_model), storage)
        judge.check()
        tables.print_reliability(console, check_judge(rows, judge, storage))


@app.command()
def report(
    run_id: Annotated[str, typer.Argument(help="Run id or exported JSON file.")],
    out: Annotated[
        Path | None, typer.Option(help="HTML file to write. Default: in the run folder.")
    ] = None,
) -> None:
    """Write a static HTML report."""
    with _session() as storage:
        data = load_run_reference(run_id, storage)
        path = out or storage.run_dir(data.run.id) / "report.html"
        write_report(data, path)
        console.print(f"Wrote {escape(str(path))}")


@app.command()
def export(
    run_id: Annotated[str, typer.Argument(help="Run id.")],
    out: Annotated[Path, typer.Option(help="JSON file to write.")],
) -> None:
    """Export a run as JSON, for example to commit it as a CI baseline."""
    with _session() as storage:
        export_run(storage.load_run(run_id), out)
        console.print(f"Wrote {escape(str(out))}")


@app.command()
def dashboard(
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8501,
) -> None:
    """Open the Streamlit dashboard."""
    from importlib.util import find_spec

    if find_spec("streamlit") is None:
        errors.print("[bold red]Error:[/] run: pip install 'ragprobe\\[dashboard]'")
        raise typer.Exit(2)
    script = Path(__file__).parent.parent / "dashboard" / "app.py"
    command = [sys.executable, "-m", "streamlit", "run", str(script)]
    command += ["--server.address", host, "--server.port", str(port)]
    command += ["--client.toolbarMode", "viewer"]
    # Without this, the first start waits forever for an email address on stdin.
    command += ["--server.showEmailPrompt", "false", "--browser.gatherUsageStats", "false"]
    try:
        raise typer.Exit(subprocess.run(command, check=False).returncode)
    except KeyboardInterrupt:
        raise typer.Exit(0) from None


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
) -> None:
    """Serve stored runs over a read-only HTTP API."""
    import uvicorn

    uvicorn.run("ragprobe.api.app:app", host=host, port=port)


def _evaluate(
    target: LoadedTarget,
    testset: Path | None,
    storage: Storage,
    no_judge: bool,
    judge_model: str | None,
    options: RunOptions,
) -> RunData:
    path = testset or (Path(target.config.testset) if target.config.testset else None)
    if path is None:
        raise ConfigError(f"{target.config.name}: pass --testset or set 'testset' in the config")
    judge = None
    if not no_judge:
        judge = create_judge(_judge_config(target.config.judge, judge_model), storage)
    with _progress() as update:
        return run_evaluation(target, path, storage, judge, options, update)


def _judge_config(config: JudgeConfig, model: str | None) -> JudgeConfig:
    if model is None or model == config.model:
        return config
    # Prices belong to the configured model, not to the override.
    return config.model_copy(update={"model": model, "pricing": None})


def _target_paths(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise ConfigError(f"Config folder not found: {folder}")
    paths = []
    for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.yml")]):
        if "adapter" in read_yaml_mapping(path):
            paths.append(path)
        else:
            console.print(f"Skipping {escape(path.name)}: not a target config (no 'adapter').")
    if not paths:
        raise ConfigError(f"No target configs in {folder}")
    return paths


@contextmanager
def _progress() -> Iterator[Any]:
    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn())
    with Progress(*columns, console=errors, transient=True) as progress:
        tasks: dict[str, TaskID] = {}

        def update(stage: str, done: int, total: int) -> None:
            if stage not in tasks:
                tasks[stage] = progress.add_task(stage, total=total)
            progress.update(tasks[stage], completed=done)

        yield update
