"""Reading, writing and fingerprinting JSONL test sets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from ragprobe.config import describe_errors
from ragprobe.errors import ConfigError
from ragprobe.models import ReviewStatus, TestItem


def load_testset(path: Path, *, reviewed_only: bool = False) -> list[TestItem]:
    """Load a test set, reporting the line number of the first invalid item."""
    try:
        lines = path.read_text(encoding="utf-8-sig").split("\n")
    except FileNotFoundError as exc:
        raise ConfigError(f"Test set not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read test set {path}: {exc}") from exc

    items: list[TestItem] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = TestItem.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
        except ValidationError as exc:
            raise ConfigError(f"{path}:{number}: invalid item:\n{describe_errors(exc)}") from exc
        if item.id in seen:
            raise ConfigError(f"{path}:{number}: duplicate id '{item.id}'")
        seen.add(item.id)
        items.append(item)

    if not items:
        raise ConfigError(f"Test set {path} is empty")
    if reviewed_only:
        items = [item for item in items if item.status is ReviewStatus.REVIEWED]
        if not items:
            raise ConfigError(
                f"Test set {path} has no reviewed items. Check them and set "
                '"status": "reviewed", or run without --reviewed-only.'
            )
    return items


def save_testset(path: Path, items: Iterable[TestItem]) -> None:
    """Write items as JSONL, keeping Arabic and Hebrew readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item.model_dump(mode="json"), ensure_ascii=False) for item in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def testset_hash(items: Iterable[TestItem]) -> str:
    """Fingerprint what is asked and expected, ignoring item order and review status."""
    content = sorted(
        json.dumps(item.model_dump(mode="json", exclude={"status"}), sort_keys=True)
        for item in items
    )
    return hashlib.sha256("\n".join(content).encode()).hexdigest()[:16]


testset_hash.__test__ = False  # type: ignore[attr-defined]  # not a pytest test
