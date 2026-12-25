"""Building the judge described by a config."""

from __future__ import annotations

from ragprobe.config import JudgeConfig
from ragprobe.judge.base import Judge
from ragprobe.storage.repository import Storage


def create_judge(config: JudgeConfig, storage: Storage) -> Judge:
    """Create a judge. Add further providers here."""
    # Imported on demand: the SDK is slow to load and runs without a judge do not need it.
    from ragprobe.judge.claude import PRICES, ClaudeProvider

    return Judge(
        ClaudeProvider(config.model, config.effort),
        storage,
        pricing=config.pricing or PRICES.get(config.model),
        concurrency=config.concurrency,
    )
