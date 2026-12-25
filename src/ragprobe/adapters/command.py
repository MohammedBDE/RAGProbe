"""Adapter for targets that are command line programs."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from ragprobe.config import CommandAdapterConfig
from ragprobe.errors import AdapterError, ConfigError
from ragprobe.processes import new_group_options, resolve_command, stop_process_tree

_OUTPUT_PREVIEW = 300


class CommandAdapter:
    """Runs a command per question, so latency includes the program's startup time."""

    def __init__(self, config: CommandAdapterConfig) -> None:
        self.cwd = Path(config.cwd).resolve() if config.cwd else None
        if self.cwd is not None and not self.cwd.is_dir():
            raise ConfigError(f"adapter.cwd does not exist: {self.cwd}")
        self.timeout = config.timeout
        try:
            self.args = resolve_command(config.command, self.cwd)
        except ValueError as exc:
            raise ConfigError(f"Invalid adapter.command: {exc}") from exc

    def ask(self, question: str) -> Any:  # noqa: ANN401 - raw target output
        """Run the command once with the question on stdin."""
        try:
            process = subprocess.Popen(
                self.args,
                cwd=self.cwd,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **new_group_options(),
            )
        except OSError as exc:
            raise AdapterError(f"Could not run '{self.args[0]}': {exc}") from exc

        try:
            stdout, stderr = process.communicate(question.encode("utf-8"), timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            raise AdapterError(
                f"The command did not finish within {self.timeout:g}s", retryable=True
            ) from exc
        finally:
            if process.poll() is None:
                stop_process_tree(process)

        output = stdout.decode("utf-8", errors="replace").strip()
        if process.returncode != 0:
            message = stderr.decode("utf-8", errors="replace").strip()[-_OUTPUT_PREVIEW:]
            raise AdapterError(f"The command exited with code {process.returncode}: {message}")
        try:
            return json.loads(output)
        except json.JSONDecodeError as exc:
            raise AdapterError(
                f"The command did not print JSON on stdout: {output[:_OUTPUT_PREVIEW]!r}"
            ) from exc

    def close(self) -> None:
        """Nothing to release."""
