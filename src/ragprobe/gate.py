"""Deciding whether a run is good enough to merge."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragprobe.compare import MetricDelta, compare_runs
from ragprobe.config import describe_errors, read_yaml_mapping
from ragprobe.errors import ConfigError
from ragprobe.metrics.aggregate import LOWER_IS_BETTER, MetricSummary, summarize
from ragprobe.storage.records import RunData, RunStatus

_TOLERANCE = 1e-9


class Rule(BaseModel):
    """Limits for one metric. ``max_*`` changes compare with the baseline run."""

    model_config = ConfigDict(extra="forbid")

    max_drop: float | None = Field(default=None, ge=0)
    max_increase: float | None = Field(default=None, ge=0)
    max_increase_pct: float | None = Field(default=None, ge=0)
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _not_empty(self) -> Rule:
        if all(value is None for value in self.model_dump().values()):
            raise ValueError("the rule sets no limit")
        return self


class Thresholds(BaseModel):
    """Contents of a thresholds file."""

    model_config = ConfigDict(extra="forbid")

    metrics: dict[str, Rule] = Field(min_length=1)
    # Share of baseline-scored questions that may go unscored before the gate fails.
    max_unscored: float = Field(default=0.1, ge=0, le=1)

    @model_validator(mode="after")
    def _limits_match_direction(self) -> Thresholds:
        for name, rule in self.metrics.items():
            if name in LOWER_IS_BETTER and rule.max_drop is not None:
                raise ValueError(f"{name}: lower is better, use max_increase instead of max_drop")
            increases = (rule.max_increase, rule.max_increase_pct)
            if name not in LOWER_IS_BETTER and any(value is not None for value in increases):
                raise ValueError(f"{name}: higher is better, use max_drop instead of max_increase")
        return self


class Check(BaseModel):
    """The outcome of one limit."""

    metric: str
    passed: bool
    message: str


class GateResult(BaseModel):
    """All checks, plus anything that makes the comparison less trustworthy."""

    checks: list[Check]
    warnings: list[str]

    @property
    def passed(self) -> bool:
        """True when every check passed."""
        return all(check.passed for check in self.checks)


def load_thresholds(path: Path) -> Thresholds:
    """Read a thresholds file."""
    try:
        return Thresholds.model_validate(read_yaml_mapping(path))
    except ValidationError as exc:
        raise ConfigError(f"Invalid thresholds {path}:\n{describe_errors(exc)}") from exc


def evaluate_gate(baseline: RunData, candidate: RunData, thresholds: Thresholds) -> GateResult:
    """Check a candidate run against a baseline.

    A metric that vanished, or that covers clearly fewer questions than before, fails the
    gate: otherwise removing hard questions or breaking the judge would look like success.
    """
    if candidate.run.status is not RunStatus.COMPLETED:
        message = f"run {candidate.run.id} is {candidate.run.status}"
        return GateResult(checks=[Check(metric="run", passed=False, message=message)], warnings=[])

    comparison = compare_runs(baseline, candidate)
    if comparison.shared_questions == 0:
        raise ConfigError("The two runs have no questions in common")
    deltas = {delta.metric: delta for delta in comparison.metrics}
    old_summary, new_summary = summarize(baseline.results), summarize(candidate.results)

    checks: list[Check] = []
    for name, rule in thresholds.metrics.items():
        old, new = old_summary.get(name), new_summary.get(name)
        if old is None and new is None:
            known = ", ".join(new_summary)
            raise ConfigError(f"Neither run measured '{name}'. Measured metrics: {known}")
        checks.extend(_check_coverage(name, old, new, thresholds.max_unscored))
        if new is not None and new.value is not None:
            checks.extend(_check_absolute(name, rule, new.value))
            checks.extend(_check_change(name, rule, deltas.get(name)))
    return GateResult(checks=checks, warnings=comparison.warnings)


def _check_coverage(
    name: str, old: MetricSummary | None, new: MetricSummary | None, max_unscored: float
) -> list[Check]:
    before, after = (old.n if old else 0), (new.n if new else 0)
    if after == 0:
        return [Check(metric=name, passed=False, message="no question was scored")]
    if after < before * (1 - max_unscored) - _TOLERANCE:
        message = f"only {after} questions scored, {before} in the baseline"
        return [Check(metric=name, passed=False, message=message)]
    return []


def _check_absolute(name: str, rule: Rule, value: float) -> list[Check]:
    checks = []
    if rule.min is not None:
        message = f"{value:.4g} (minimum {rule.min:g})"
        checks.append(Check(metric=name, passed=value >= rule.min - _TOLERANCE, message=message))
    if rule.max is not None:
        message = f"{value:.4g} (maximum {rule.max:g})"
        checks.append(Check(metric=name, passed=value <= rule.max + _TOLERANCE, message=message))
    return checks


def _check_change(name: str, rule: Rule, delta: MetricDelta | None) -> list[Check]:
    limits = (rule.max_drop, rule.max_increase, rule.max_increase_pct)
    if all(limit is None for limit in limits):
        return []
    if delta is None or delta.delta is None:
        message = "cannot be compared: the baseline has no value for the shared questions"
        return [Check(metric=name, passed=False, message=message)]

    before, after, change = delta.baseline.value, delta.candidate.value, delta.delta
    assert before is not None and after is not None
    moved = f"{before:.4g} -> {after:.4g}"
    checks = []
    if rule.max_drop is not None:
        passed = -change <= rule.max_drop + _TOLERANCE
        message = f"{moved} (allowed drop {rule.max_drop:g})"
        checks.append(Check(metric=name, passed=passed, message=message))
    if rule.max_increase is not None:
        passed = change <= rule.max_increase + _TOLERANCE
        message = f"{moved} (allowed increase {rule.max_increase:g})"
        checks.append(Check(metric=name, passed=passed, message=message))
    if rule.max_increase_pct is not None:
        passed = change <= before * rule.max_increase_pct / 100 + _TOLERANCE
        message = f"{moved} (allowed increase {rule.max_increase_pct:g}%)"
        checks.append(Check(metric=name, passed=passed, message=message))
    return checks
