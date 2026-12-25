"""Moving runs in and out of the database as JSON files."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from ragprobe.errors import StorageError
from ragprobe.storage import RunData, Storage


def export_run(data: RunData, path: Path) -> None:
    """Write a run as JSON, for example to commit it as a CI baseline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")


def load_run_reference(reference: str, storage: Storage) -> RunData:
    """Load a run by id, unambiguous id prefix, or path to an exported ``.json`` file."""
    if not reference.endswith(".json"):
        return storage.load_run(reference)
    path = Path(reference)
    try:
        return RunData.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise StorageError(f"Exported run not found: {path}") from exc
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise StorageError(f"{path} is not a run exported by RAGProbe") from exc
