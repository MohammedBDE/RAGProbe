"""Target configuration: loading, validation and secret-free snapshots.

Relative paths in a config are resolved against the directory RAGProbe runs from
(normally the project root), not against the config file.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragprobe.errors import ConfigError

DEFAULT_JUDGE_MODEL = "claude-opus-5-6"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SECRET_KEY = re.compile(
    r"(api[-_]?key|token(?!s|iz)|secret|password|passwd|authorization|cookie|credential)", re.I
)
_USERINFO = re.compile(r"(?<=://)[^/@\s]+@")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HttpAdapterConfig(_Strict):
    """POST ``{"question": ...}`` to a URL."""

    type: Literal["http"]
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    timeout: float = Field(default=60, gt=0)


class PythonAdapterConfig(_Strict):
    """Call ``ask(question)`` in this process. ``target`` looks like ``package.module:ask``."""

    type: Literal["python"]
    target: str
    path: str | None = None


class CommandAdapterConfig(_Strict):
    """Run a command per question: question on stdin, JSON on stdout."""

    type: Literal["command"]
    command: str | list[str]
    cwd: str | None = None
    timeout: float = Field(default=120, gt=0)


AdapterConfig = Annotated[
    HttpAdapterConfig | PythonAdapterConfig | CommandAdapterConfig, Field(discriminator="type")
]


class LaunchConfig(_Strict):
    """How to start the target application, and how to know that it is ready."""

    command: str | list[str]
    health_url: str
    cwd: str | None = None
    env_file: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    startup_timeout: float = Field(default=60, gt=0)


class ExecutionConfig(_Strict):
    """Concurrency and retry behaviour when querying the target."""

    concurrency: int = Field(default=4, ge=1, le=64)
    retries: int = Field(default=2, ge=0, le=10)
    backoff: float = Field(default=1.0, ge=0)


class Pricing(_Strict):
    """USD per million tokens."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Return the cost in USD of the given token counts."""
        total = input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok
        return total / 1_000_000


class JudgeConfig(_Strict):
    """Which LLM grades the answers, and how hard it thinks."""

    provider: Literal["anthropic"] = "anthropic"
    model: str = DEFAULT_JUDGE_MODEL
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    concurrency: int = Field(default=4, ge=1, le=32)
    pricing: Pricing | None = None


class TargetConfig(_Strict):
    """Everything RAGProbe needs to know about one application under test."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    adapter: AdapterConfig
    launch: LaunchConfig | None = None
    testset: str | None = None
    docs_dir: str | None = None
    k: int = Field(default=5, ge=1)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    semantic_similarity: bool = False
    pricing: Pricing | None = None
    # Free-form facts about the target: model, chunk_size, prompt_version, git_commit...
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class LoadedTarget(BaseModel):
    """A validated config plus the snapshot that is safe to store."""

    config: TargetConfig
    snapshot: dict[str, Any]


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file that must contain a mapping at the top level."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"File not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return data


def load_target(path: Path) -> LoadedTarget:
    """Load a target config, expanding ``${VAR}`` references from the environment.

    The snapshot is taken before expansion, so values that come from environment
    variables never reach the database.
    """
    raw = read_yaml_mapping(path)
    try:
        config = TargetConfig.model_validate(_expand_env(raw, path))
    except ValidationError as exc:
        raise ConfigError(f"Invalid target config {path}:\n{describe_errors(exc)}") from exc
    return LoadedTarget(config=config, snapshot=redact(raw))


def describe_errors(exc: ValidationError) -> str:
    """Format validation errors as readable lines, without echoing the input values."""
    return "\n".join(
        f"  - {'.'.join(str(part) for part in error['loc']) or '(root)'}: {error['msg']}"
        for error in exc.errors()
    )


def redact(value: Any, key: str = "") -> Any:  # noqa: ANN401 - walks arbitrary YAML
    """Return a copy with secret-looking values replaced by ``***``.

    Every value under ``env`` or ``headers`` is hidden, because any of them may be secret.
    """
    if isinstance(value, dict):
        if key in {"env", "headers"}:
            return {name: "***" for name in value}
        return {name: redact(item, str(name)) for name, item in value.items()}
    if isinstance(value, list):
        return [redact(item, key) for item in value]
    if value is not None and _SECRET_KEY.search(key):
        return "***"
    if isinstance(value, str):
        return _USERINFO.sub("***@", value)
    return value


def _expand_env(value: Any, path: Path) -> Any:  # noqa: ANN401 - walks arbitrary YAML
    if isinstance(value, dict):
        return {key: _expand_env(item, path) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item, path) for item in value]
    if not isinstance(value, str):
        return value

    def lookup(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ConfigError(f"{path} uses ${{{name}}}, but that variable is not set")
        return os.environ[name]

    return _ENV_PATTERN.sub(lookup, value)
