"""Exceptions raised by RAGProbe.

Everything derives from :class:`RagProbeError`, so the CLI can show one clear line
for expected failures and keep tracebacks for real bugs.
"""


class RagProbeError(Exception):
    """Base class for every expected RAGProbe failure."""


class ConfigError(RagProbeError):
    """A config or test set file is missing, malformed or inconsistent."""


class LaunchError(RagProbeError):
    """The target application could not be started or never became healthy."""


class AdapterError(RagProbeError):
    """The target did not return a usable answer.

    ``retryable`` separates transient problems (timeouts, HTTP 5xx) from permanent
    ones (a malformed response), which would fail the same way every time.
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.attempts = 1


class JudgeError(RagProbeError):
    """The LLM judge did not return a usable verdict."""


class StorageError(RagProbeError):
    """A run could not be found or read."""
