"""Read-only HTTP API over stored runs.

There is no authentication: runs contain documents and answers, so keep the API on
localhost or behind something that authenticates.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ragprobe import __version__
from ragprobe.compare import Comparison, compare_runs
from ragprobe.errors import StorageError
from ragprobe.metrics.aggregate import (
    Summary,
    summarize,
    summarize_by_language,
    summarize_by_tag,
)
from ragprobe.storage import RunData, RunInfo, Storage


class RunSummary(BaseModel):
    """Metrics of a run, overall and broken down."""

    run: RunInfo
    overall: Summary
    by_language: dict[str, Summary]
    by_tag: dict[str, Summary]


def get_storage() -> Iterator[Storage]:
    """Open the storage for one request."""
    storage = Storage()
    try:
        yield storage
    finally:
        storage.close()


StorageDep = Annotated[Storage, Depends(get_storage)]
app = FastAPI(title="RAGProbe", version=__version__)


@app.exception_handler(StorageError)
def _not_found(request: Request, exc: StorageError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    """Report readiness."""
    return {"status": "ok"}


@app.get("/runs")
def list_runs(storage: StorageDep) -> list[RunInfo]:
    """List runs, newest first."""
    return storage.list_runs()


@app.get("/runs/{run_id}")
def get_run(run_id: str, storage: StorageDep) -> RunData:
    """Return a run with every result."""
    return storage.load_run(run_id)


@app.get("/runs/{run_id}/summary")
def get_summary(run_id: str, storage: StorageDep) -> RunSummary:
    """Return the metrics of a run."""
    data = storage.load_run(run_id)
    return RunSummary(
        run=data.run,
        overall=summarize(data.results),
        by_language=summarize_by_language(data.results),
        by_tag=summarize_by_tag(data.results),
    )


@app.get("/compare")
def compare(baseline: str, candidate: str, storage: StorageDep) -> Comparison:
    """Compare two runs."""
    return compare_runs(storage.load_run(baseline), storage.load_run(candidate))
