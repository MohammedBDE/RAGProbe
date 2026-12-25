import json

import pytest
from typer.testing import CliRunner

from ragprobe.cli import main as cli
from ragprobe.exchange import export_run
from ragprobe.storage import Storage

runner = CliRunner()


@pytest.fixture(autouse=True)
def working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def demo_config(tmp_path, project_root):
    """The demo app through the in-process adapter, so no server is needed."""

    def write(name="demo", target="ragprobe.demo.engine:ask"):
        folder = tmp_path / "configs"
        folder.mkdir(exist_ok=True)
        path = folder / f"{name}.yaml"
        config = {
            "name": name,
            "testset": str(project_root / "data" / "examples" / "demo.jsonl"),
            "adapter": {"type": "python", "target": target},
        }
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    return write


def invoke(*args, code=0):
    result = runner.invoke(cli.app, [str(arg) for arg in args])
    assert result.exit_code == code, result.output
    # Long paths wrap messages at different places on each machine.
    return " ".join(result.output.split())


def stored_run_ids():
    storage = Storage()
    try:
        return [info.id for info in storage.list_runs()]
    finally:
        storage.close()


def test_run_compare_gate_report_cycle(demo_config, project_root, tmp_path):
    assert "hit@5" in invoke("run", "--target", demo_config(), "--no-judge")
    invoke("run", "--target", demo_config(), "--no-judge", "--export", "base.json")
    new, old = stored_run_ids()
    assert "No question changed" in invoke("compare", old, new)
    thresholds = project_root / "configs" / "thresholds.yaml"
    gate = ("gate", "--run", new, "--baseline", "base.json", "--thresholds", thresholds)
    assert "Gate passed" in invoke(*gate)
    invoke("report", new, "--out", "report.html")
    assert "museum_ar.txt" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert new[:15] in invoke("runs")


def test_gate_exits_with_one_on_a_regression(tmp_path, make_run, make_result):
    for name, value in (("old", 1.0), ("new", 0.0)):
        export_run(make_run(name, [make_result(scores={"mrr": value})]), tmp_path / f"{name}.json")
    (tmp_path / "t.yaml").write_text("metrics: {mrr: {max_drop: 0.1}}")
    output = invoke(
        "gate", "--run", "new.json", "--baseline", "old.json", "--thresholds", "t.yaml", code=1
    )
    assert "Gate failed" in output


def test_run_all_continues_after_a_broken_target(demo_config, tmp_path):
    demo_config("broken", target="no_such_module:ask")
    folder = demo_config("good").parent
    (folder / "thresholds.yaml").write_text("metrics: {}")
    output = invoke("run-all", "--configs", folder, "--no-judge", code=1)
    assert "Skipping thresholds.yaml" in output
    assert len(stored_run_ids()) == 2


def test_user_mistakes_exit_with_two(demo_config):
    assert "File not found" in invoke("run", "--target", "missing.yaml", code=2)
    assert "Run not found" in invoke("compare", "x", "y", code=2)
    assert "no reviewed items" in invoke(
        "run", "--target", demo_config(), "--no-judge", "--reviewed-only", code=2
    )


def test_missing_credentials_are_reported_before_running(demo_config, monkeypatch, tmp_path):
    # Hide any login profile of the machine the tests run on.
    for name in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    assert "--no-judge" in invoke("run", "--target", demo_config(), code=2)
    assert stored_run_ids() == []


def test_generated_files_are_not_overwritten(tmp_path, demo_config):
    invoke("run", "--target", demo_config(), "--no-judge")
    [run_id] = stored_run_ids()
    invoke("label-template", run_id, "--out", "labels.csv")
    assert "already exists" in invoke("label-template", run_id, "--out", "labels.csv", code=2)
    assert "human_label" in invoke("judge-check", "--labels", "labels.csv", code=2)
    assert "already exists" in invoke(
        "generate-testset", "--docs", ".", "--out", "labels.csv", code=2
    )


def test_interrupt_exits_with_130(demo_config, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_evaluation", interrupt)
    invoke("run", "--target", demo_config(), "--no-judge", code=130)


def test_judge_model_override_drops_configured_prices():
    config = cli.JudgeConfig(pricing={"input_per_mtok": 1, "output_per_mtok": 1})
    assert cli._judge_config(config, "other").pricing is None
    assert cli._judge_config(config, None) is config


def test_dashboard_starts_without_asking_for_an_email(monkeypatch):
    commands = []

    class Finished:
        returncode = 0

    def fake_run(command, check):
        commands.append(command)
        return Finished()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    invoke("dashboard", "--port", 9999)
    [command] = commands
    assert command[command.index("--server.showEmailPrompt") + 1] == "false"
    assert command[command.index("--server.port") + 1] == "9999"
