"""Judge provider for the Anthropic Claude API."""

from __future__ import annotations

from typing import TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from ragprobe.config import Pricing
from ragprobe.errors import ConfigError, JudgeError
from ragprobe.judge.base import ProviderReply

VerdictT = TypeVar("VerdictT", bound=BaseModel)

# USD per million tokens, first-party API, December 2026. Override with judge.pricing.
PRICES = {
    "claude-opus-5-6": Pricing(input_per_mtok=4, output_per_mtok=20),
    "claude-opus-5-5": Pricing(input_per_mtok=4, output_per_mtok=20),
    "claude-sonnet-5-6": Pricing(input_per_mtok=2, output_per_mtok=10),
    "claude-haiku-5-5": Pricing(input_per_mtok=0.10, output_per_mtok=0.50),
}

_MAX_TOKENS = 16_000
_SCHEMA_ATTEMPTS = 2
_NO_CREDENTIALS = (
    "The LLM judge needs Anthropic credentials. Set ANTHROPIC_API_KEY (for example in .env), "
    "or skip the judge metrics with --no-judge."
)


class ClaudeProvider:
    """Requests schema-constrained verdicts from Claude.

    The SDK retries rate limits, overload and connection errors with backoff. A refusal is
    reported as a judge error rather than sent to a fallback model, because every verdict
    of a run has to come from the model the run says it used.
    """

    name = "anthropic"

    def __init__(
        self,
        model: str,
        effort: str = "medium",
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.settings = f"effort={effort}"
        self._effort = effort
        try:
            self._client = client or anthropic.Anthropic(max_retries=4, timeout=180)
        except anthropic.AnthropicError as exc:
            raise ConfigError(_NO_CREDENTIALS) from exc

    def check(self) -> None:
        """Look the model up, which validates the credentials without spending tokens."""
        try:
            self._client.models.retrieve(self.model)
        except anthropic.AuthenticationError as exc:
            raise ConfigError(f"Anthropic rejected the credentials. {_NO_CREDENTIALS}") from exc
        except anthropic.NotFoundError as exc:
            raise ConfigError(f"Judge model not found: {self.model}") from exc
        except anthropic.APIConnectionError as exc:
            raise ConfigError(f"Cannot reach the Anthropic API: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise ConfigError(f"The Anthropic API refused the request: {exc.message}") from exc
        except (anthropic.AnthropicError, TypeError) as exc:
            # Without any credentials the SDK fails before sending a request.
            raise ConfigError(_NO_CREDENTIALS) from exc

    def complete(self, system: str, user: str, schema: type[VerdictT]) -> ProviderReply[VerdictT]:
        """Ask for one verdict, trying once more if the reply does not fit the schema."""
        problem = ""
        for _ in range(_SCHEMA_ATTEMPTS):
            try:
                response = self._client.messages.parse(
                    model=self.model,
                    max_tokens=_MAX_TOKENS,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_config={"effort": self._effort},
                    output_format=schema,
                )
            except anthropic.APIStatusError as exc:
                raise JudgeError(
                    f"Judge request failed ({exc.status_code}): {exc.message}"
                ) from exc
            except anthropic.APIError as exc:
                raise JudgeError(f"Judge request failed: {exc}") from exc
            except (ValidationError, ValueError) as exc:
                problem = f"the reply does not match the schema ({type(exc).__name__})"
                continue

            if response.stop_reason == "end_turn" and response.parsed_output is not None:
                return ProviderReply(
                    verdict=response.parsed_output,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                )
            problem = f"stop reason '{response.stop_reason}'"
            if response.stop_reason != "schema_enforcement_failed":
                break
        raise JudgeError(f"The judge gave no usable verdict: {problem}")
