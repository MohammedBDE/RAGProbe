"""Helpers for starting child processes and reliably stopping all of them."""

from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

PYTHON_PLACEHOLDER = "{python}"


def resolve_command(command: str | list[str], cwd: Path | None) -> list[str]:
    """Turn a configured command into an argument list, without using a shell.

    ``{python}`` stands for the interpreter running RAGProbe. The executable is looked
    up relative to ``cwd`` first and then on PATH, so ``.venv/bin/python`` and
    Windows launchers such as ``npm.cmd`` both work.
    """
    if isinstance(command, list):
        args = list(command)
    elif os.name == "nt":
        # POSIX rules would eat the backslashes of Windows paths.
        args = [part.strip('"') for part in shlex.split(command, posix=False)]
    else:
        args = shlex.split(command)
    if not args:
        raise ValueError("the command is empty")

    args = [part.replace(PYTHON_PLACEHOLDER, sys.executable) for part in args]
    executable = args[0]
    has_directory = any(sep in executable for sep in ("/", "\\"))
    local = (cwd or Path.cwd()) / executable
    found = shutil.which(str(local)) if has_directory else shutil.which(executable)
    args[0] = found or executable
    return args


def new_group_options() -> dict[str, Any]:
    """Popen options that keep Ctrl+C from reaching the child before RAGProbe handles it."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def stop_process_tree(process: subprocess.Popen[Any], grace: float = 5.0) -> None:
    """Stop a process started with :func:`new_group_options`, and all its descendants.

    Asks politely first and kills whatever is still alive after ``grace`` seconds.
    Safe to call when the process has already exited.
    """
    members = _descendants(process.pid)
    with contextlib.suppress(psutil.Error):
        if process.poll() is None:
            members.append(psutil.Process(process.pid))

    if os.name != "nt":
        # Also reaches children whose parent has already exited.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGTERM)
    for member in members:
        with contextlib.suppress(psutil.Error):
            member.terminate()

    _, alive = psutil.wait_procs(members, timeout=grace)
    if os.name != "nt":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    for member in alive:
        with contextlib.suppress(psutil.Error):
            member.kill()
    psutil.wait_procs(alive, timeout=grace)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=grace)


def _descendants(pid: int) -> list[psutil.Process]:
    """Find all descendants, including those of a root process that already exited."""
    with contextlib.suppress(psutil.Error):
        return psutil.Process(pid).children(recursive=True)
    found: list[psutil.Process] = []
    for candidate in psutil.process_iter(["ppid"]):
        if candidate.info["ppid"] == pid:
            found.append(candidate)
            with contextlib.suppress(psutil.Error):
                found.extend(candidate.children(recursive=True))
    return found
