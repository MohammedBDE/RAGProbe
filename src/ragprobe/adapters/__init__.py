"""Adapters: the ways RAGProbe can ask a target a question."""

from ragprobe.adapters.base import Adapter, parse_response
from ragprobe.adapters.command import CommandAdapter
from ragprobe.adapters.http import HttpAdapter
from ragprobe.adapters.python import PythonAdapter
from ragprobe.config import AdapterConfig, HttpAdapterConfig, PythonAdapterConfig

__all__ = [
    "Adapter",
    "CommandAdapter",
    "HttpAdapter",
    "PythonAdapter",
    "create_adapter",
    "parse_response",
]


def create_adapter(config: AdapterConfig) -> Adapter:
    """Build the adapter described by a target config."""
    if isinstance(config, HttpAdapterConfig):
        return HttpAdapter(config)
    if isinstance(config, PythonAdapterConfig):
        return PythonAdapter(config)
    return CommandAdapter(config)
