"""HTTP interface of the demo app."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from ragprobe.demo.engine import ask

app = FastAPI(title="RAGProbe demo RAG app")


class Question(BaseModel):
    """Request body of ``/ask``."""

    question: str


@app.get("/health")
def health() -> dict[str, str]:
    """Report readiness."""
    return {"status": "ok"}


@app.post("/ask")
def ask_question(body: Question) -> dict[str, Any]:
    """Answer one question."""
    return ask(body.question)
