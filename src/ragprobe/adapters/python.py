"""Adapter for targets that are importable Python functions."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ragprobe.config import PythonAdapterConfig
from ragprobe.errors import AdapterError, ConfigError


class PythonAdapter:
    """Calls ``ask(question)`` inside the RAGProbe process.

    The function shares RAGProbe's interpreter and dependencies, must be thread-safe
    when concurrency is above 1, and cannot be interrupted by a timeout. Use the http
    or command adapter when any of that is a problem.
    """

    def __init__(self, config: PythonAdapterConfig) -> None:
        self.target = config.target
        self._function = _import_function(config)

    def ask(self, question: str) -> Any:  # noqa: ANN401 - raw target output
        """Call the function. Its exceptions are reported, not retried."""
        try:
            return self._function(question)
        except Exception as exc:
            raise AdapterError(f"{self.target} raised {type(exc).__name__}: {exc}") from exc

    def close(self) -> None:
        """Nothing to release."""


def _import_function(config: PythonAdapterConfig) -> Callable[[str], Any]:
    module_name, separator, attribute = config.target.partition(":")
    if not separator or not module_name or not attribute:
        raise ConfigError(f"adapter.target must look like 'module:function', got '{config.target}'")
    if config.path:
        directory = str(Path(config.path).resolve())
        if directory not in sys.path:
            sys.path.insert(0, directory)
    try:
        function = getattr(importlib.import_module(module_name), attribute)
    except AttributeError as exc:
        raise ConfigError(f"Module '{module_name}' has no attribute '{attribute}'") from exc
    except Exception as exc:  # the target's own import-time code can raise anything
        raise ConfigError(f"Cannot import '{module_name}': {type(exc).__name__}: {exc}") from exc
    if not callable(function):
        raise ConfigError(f"'{config.target}' is not callable")
    return function
