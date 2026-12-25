"""Adapter for targets that expose an HTTP endpoint."""

from __future__ import annotations

from typing import Any

import httpx

from ragprobe.config import HttpAdapterConfig
from ragprobe.errors import AdapterError

_RETRYABLE_STATUS = {408, 425, 429}
_BODY_PREVIEW = 300


class HttpAdapter:
    """POSTs ``{"question": ...}`` and expects a JSON object back."""

    def __init__(
        self, config: HttpAdapterConfig, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.url = config.url
        self._client = httpx.Client(
            headers=config.headers, timeout=config.timeout, transport=transport
        )

    def ask(self, question: str) -> Any:  # noqa: ANN401 - raw target output
        """Send one question."""
        try:
            response = self._client.post(self.url, json={"question": question})
        except httpx.TimeoutException as exc:
            raise AdapterError(f"Timed out waiting for {self.url}", retryable=True) from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise AdapterError(
                f"Request to {self.url} failed: {exc}",
                retryable=isinstance(exc, httpx.TransportError),
            ) from exc

        if not response.is_success:
            status = response.status_code
            raise AdapterError(
                f"{self.url} returned HTTP {status}: {response.text[:_BODY_PREVIEW]}",
                retryable=status >= 500 or status in _RETRYABLE_STATUS,
            )
        try:
            return response.json()
        except ValueError as exc:
            raise AdapterError(
                f"{self.url} did not return JSON: {response.text[:_BODY_PREVIEW]}"
            ) from exc

    def close(self) -> None:
        """Close pooled connections."""
        self._client.close()
