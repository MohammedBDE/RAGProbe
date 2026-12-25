"""Showing metric values consistently in the terminal, reports and dashboard."""

from __future__ import annotations

NOT_GRADED = (
    "This run did not use the LLM judge: only retrieval and citations were checked, "
    "so a question can pass with a wrong answer."
)


def format_metric(name: str, value: float | None, *, signed: bool = False) -> str:
    """Format a value with the unit of its metric."""
    if value is None:
        return "n/a"
    sign = "+" if signed else ""
    if name.endswith("_ms"):
        return f"{value:{sign},.0f} ms"
    if name.endswith("_usd"):
        number = f"{abs(value):.5f}"
        prefix = "-" if value < 0 else sign
        return f"{prefix}${number}"
    if name == "error_rate":
        return f"{value * 100:{sign}.1f}%"
    return f"{value:{sign}.3f}"
