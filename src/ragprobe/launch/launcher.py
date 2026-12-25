"""Run a target application for the duration of an evaluation."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from types import TracebackType
from typing import IO

import httpx
from dotenv import dotenv_values

from ragprobe.config import LaunchConfig
from ragprobe.errors import LaunchError
from ragprobe.processes import new_group_options, resolve_command, stop_process_tree

_POLL_INTERVAL = 0.25
# Windows takes about two seconds to refuse a connection to a closed port.
_HEALTH_TIMEOUT = httpx.Timeout(2.0, connect=0.5)
_LOG_TAIL_LINES = 15


class TargetProcess:
    """Context manager that starts an app, waits until it is healthy and always stops it.

    The app is stopped on normal exit, on errors and on Ctrl+C, including while it is
    still starting up. Its output goes to ``app.stdout.log`` and ``app.stderr.log``.
    """

    def __init__(self, config: LaunchConfig, log_dir: Path) -> None:
        self.config = config
        self.stdout_path = log_dir / "app.stdout.log"
        self.stderr_path = log_dir / "app.stderr.log"
        self.process: subprocess.Popen[bytes] | None = None
        self._logs: list[IO[bytes]] = []

    def __enter__(self) -> TargetProcess:
        if self._responds():
            raise LaunchError(
                f"Something is already answering at {self.config.health_url}. Stop it first, or "
                "remove the 'launch' section to test the instance that is already running."
            )
        try:
            self._start()
            self._wait_until_healthy()
        except BaseException:  # includes Ctrl+C during startup
            self.stop()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def stop(self) -> None:
        """Stop the app and everything it started. Safe to call more than once."""
        try:
            if self.process is not None:
                stop_process_tree(self.process)
                self.process = None
        finally:
            for log in self._logs:
                log.close()
            self._logs.clear()

    def _start(self) -> None:
        cwd = Path(self.config.cwd).resolve() if self.config.cwd else Path.cwd()
        if not cwd.is_dir():
            raise LaunchError(f"launch.cwd does not exist: {cwd}")

        self.stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout = self.stdout_path.open("wb")
        self._logs.append(stdout)
        stderr = self.stderr_path.open("wb")
        self._logs.append(stderr)
        try:
            self.process = subprocess.Popen(
                resolve_command(self.config.command, cwd),
                cwd=cwd,
                env=self._environment(cwd),
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                **new_group_options(),
            )
        except (OSError, ValueError) as exc:
            raise LaunchError(f"Could not start '{self.config.command}' in {cwd}: {exc}") from exc

    def _environment(self, cwd: Path) -> dict[str, str]:
        # No .pyc files: RAGProbe must not write into the target's repository.
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
        if self.config.env_file:
            env_file = cwd / self.config.env_file
            if not env_file.is_file():
                raise LaunchError(f"launch.env_file does not exist: {env_file}")
            env.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
        env.update(self.config.env)
        return env

    def _wait_until_healthy(self) -> None:
        assert self.process is not None
        deadline = time.monotonic() + self.config.startup_timeout
        while time.monotonic() < deadline:
            exit_code = self.process.poll()
            if exit_code is not None:
                raise LaunchError(
                    f"The app exited with code {exit_code} before becoming healthy.{self._tail()}"
                )
            if self._responds(healthy_only=True):
                return
            time.sleep(_POLL_INTERVAL)
        raise LaunchError(
            f"The app did not become healthy at {self.config.health_url} within "
            f"{self.config.startup_timeout:g}s.{self._tail()}"
        )

    def _responds(self, *, healthy_only: bool = False) -> bool:
        try:
            response = httpx.get(self.config.health_url, timeout=_HEALTH_TIMEOUT, trust_env=False)
        except (httpx.HTTPError, httpx.InvalidURL):
            return False
        return response.is_success if healthy_only else True

    def _tail(self) -> str:
        for path in (self.stderr_path, self.stdout_path):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            if lines:
                tail = "\n".join(f"  {line}" for line in lines[-_LOG_TAIL_LINES:])
                return f"\nLast lines of {path}:\n{tail}"
        return " It printed no output."
