import http.server
import sys
import threading
import time

import psutil
import pytest

from ragprobe.config import LaunchConfig
from ragprobe.errors import LaunchError
from ragprobe.launch import TargetProcess

SERVER = """
import http.server, os, subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print("child", child.pid, "setting", os.environ.get("SETTING"), flush=True)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *args): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.fixture
def launch_config(tmp_path, free_port):
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    return LaunchConfig(
        command=[sys.executable, str(script), str(free_port)],
        cwd=str(tmp_path),
        health_url=f"http://127.0.0.1:{free_port}/",
        startup_timeout=30,
    )


def child_pid(target):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        words = target.stdout_path.read_text().split()
        if len(words) > 1:
            return int(words[1])
        time.sleep(0.05)
    raise AssertionError("the app printed nothing")


def test_app_and_its_children_are_stopped(launch_config, tmp_path):
    with TargetProcess(launch_config, tmp_path / "run") as target:
        pids = [target.process.pid, child_pid(target)]
        assert all(psutil.pid_exists(pid) for pid in pids)
    assert not any(psutil.pid_exists(pid) for pid in pids)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_app_is_stopped_when_the_evaluation_fails(launch_config, tmp_path, error):
    with pytest.raises(error), TargetProcess(launch_config, tmp_path / "run") as target:
        pid = target.process.pid
        raise error
    assert not psutil.pid_exists(pid)


def test_app_is_stopped_when_interrupted_during_startup(launch_config, tmp_path, monkeypatch):
    target = TargetProcess(launch_config, tmp_path / "run")
    pids = []

    def interrupt():
        pids.append(target.process.pid)
        raise KeyboardInterrupt

    monkeypatch.setattr(target, "_wait_until_healthy", interrupt)
    with pytest.raises(KeyboardInterrupt):
        target.__enter__()
    assert pids and not psutil.pid_exists(pids[0])


def test_env_file_is_read_relative_to_cwd(launch_config, tmp_path):
    (tmp_path / ".env").write_text("SETTING=from-file\n")
    config = launch_config.model_copy(update={"env_file": ".env"})
    with TargetProcess(config, tmp_path / "run") as target:
        child_pid(target)
        assert "from-file" in target.stdout_path.read_text()


def test_crash_reports_the_log_tail(launch_config, tmp_path):
    config = launch_config.model_copy(
        update={"command": [sys.executable, "-c", "raise SystemExit('no such model')"]}
    )
    with pytest.raises(LaunchError, match=r"(?s)code 1.*no such model"):
        TargetProcess(config, tmp_path / "run").__enter__()


def test_unhealthy_app_times_out_and_is_stopped(launch_config, tmp_path):
    config = launch_config.model_copy(
        update={
            "command": [sys.executable, "-c", "import time; time.sleep(60)"],
            "startup_timeout": 1,
        }
    )
    target = TargetProcess(config, tmp_path / "run")
    with pytest.raises(LaunchError, match="did not become healthy"):
        target.__enter__()
    assert target.process is None


def test_refuses_to_test_an_app_it_did_not_start(launch_config, tmp_path, free_port):
    server = http.server.HTTPServer(("127.0.0.1", free_port), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(LaunchError, match="already answering"):
            TargetProcess(launch_config, tmp_path / "run").__enter__()
    finally:
        server.shutdown()
        server.server_close()


def test_missing_paths_are_reported(launch_config, tmp_path):
    for update in ({"cwd": "no/such/dir"}, {"env_file": "missing.env"}, {"command": "no-such-exe"}):
        with pytest.raises(LaunchError):
            TargetProcess(launch_config.model_copy(update=update), tmp_path / "run").__enter__()
