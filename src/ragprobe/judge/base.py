"""The provider interface and the caching judge built on top of it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ragprobe.config import Pricing
from ragprobe.judge.prompts import Prompt
from ragprobe.storage.repository import Storage

VerdictT = TypeVar("VerdictT", bound=BaseModel)


@dataclass(frozen=True)
class ProviderReply(Generic[VerdictT]):
    """A validated verdict and what it took to get it."""

    verdict: VerdictT
    input_tokens: int
    output_tokens: int


class JudgeProvider(Protocol):
    """One LLM vendor. Implement this to add another; it must be thread-safe."""

    name: str
    model: str
    settings: str  # anything else that changes the answers, such as reasoning effort

    def check(self) -> None:
        """Raise ConfigError if the credentials or the model do not work."""
        ...

    def complete(self, system: str, user: str, schema: type[VerdictT]) -> ProviderReply[VerdictT]:
        """Return a verdict that satisfies ``schema``, or raise JudgeError."""
        ...


@dataclass(frozen=True)
class JudgeReply(Generic[VerdictT]):
    """A verdict with its cost in this run. Cached verdicts cost nothing."""

    verdict: VerdictT
    cost_usd: float | None
    cached: bool


class Judge:
    """Asks a provider for verdicts and remembers them, so reruns are cheap."""

    def __init__(
        self,
        provider: JudgeProvider,
        storage: Storage,
        pricing: Pricing | None = None,
        concurrency: int = 4,
    ) -> None:
        self.provider = provider
        self.storage = storage
        self.pricing = pricing
        self.concurrency = concurrency

    @property
    def model(self) -> str:
        """The model that produces the verdicts."""
        return self.provider.model

    def check(self) -> None:
        """Fail early when the provider is not usable."""
        self.provider.check()

    def ask(self, prompt: Prompt, user: str, schema: type[VerdictT]) -> JudgeReply[VerdictT]:
        """Return a cached verdict for exactly this input, or ask the provider."""
        key = self._cache_key(prompt, user, schema)
        if (hit := self.storage.get_cached_reply(key)) is not None:
            try:
                return JudgeReply(schema.model_validate(hit[0]), cost_usd=0.0, cached=True)
            except ValidationError:
                pass  # unusable entry: ask again

        reply = self.provider.complete(prompt.system, user, schema)
        self.storage.cache_reply(
            key, reply.verdict.model_dump(mode="json"), reply.input_tokens, reply.output_tokens
        )
        cost = self.pricing.cost(reply.input_tokens, reply.output_tokens) if self.pricing else None
        return JudgeReply(reply.verdict, cost_usd=cost, cached=False)

    def _cache_key(self, prompt: Prompt, user: str, schema: type[BaseModel]) -> str:
        parts = [
            self.provider.name,
            self.provider.model,
            self.provider.settings,
            prompt.version,
            prompt.system,
            user,
            schema.model_json_schema(),
        ]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
