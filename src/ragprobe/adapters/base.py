"""The adapter interface and validation of what targets return."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import ValidationError

from ragprobe.config import describe_errors
from ragprobe.errors import AdapterError
from ragprobe.models import TargetResponse


class Adapter(Protocol):
    """Asks one question. Implementations must be safe to call from several threads."""

    def ask(self, question: str) -> Any:  # noqa: ANN401 - raw target output
        """Return the target's raw output, or raise :class:`AdapterError`."""
        ...

    def close(self) -> None:
        """Release any resources held by the adapter."""
        ...


def parse_response(raw: Any) -> TargetResponse:  # noqa: ANN401 - raw target output
    """Validate raw target output against the RAGProbe contract."""
    try:
        return TargetResponse.model_validate(raw)
    except ValidationError as exc:
        raise AdapterError(
            f"The target's response does not match the contract:\n{describe_errors(exc)}"
        ) from exc
