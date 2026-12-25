"""HTTP bridge for AI-PDF, an app that only has a Streamlit interface.

RAGProbe starts this script with ``cwd`` set to the AI-PDF folder. It imports AI-PDF's own
modules and translates their output to the RAGProbe format, so AI-PDF stays untouched.
It uses only the standard library on top of AI-PDF's own dependencies, and must be run by
a Python interpreter that has those installed.

    python examples/bridges/ai_pdf.py --port 8770 [--retrieval-only]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bridge_server import serve

sys.dont_write_bytecode = True  # leave no __pycache__ in AI-PDF


def build_ask(retrieval_only: bool) -> Callable[[str], dict[str, Any]]:
    """Load AI-PDF's index and models once and return its question function."""
    sys.path.insert(0, str(Path.cwd() / "src"))
    from config import INDEX_PATH, TOP_K
    from retriever import retrieve
    from vector_store import load_index

    if not Path(INDEX_PATH).exists():
        raise SystemExit("AI-PDF has no index. In its folder, run: python src/build_index.py")
    chunks, vectors = load_index(INDEX_PATH)
    retrieve("warm up", chunks, vectors, 1)  # load the embedding model before reporting healthy

    def ask(question: str) -> dict[str, Any]:
        retrieved = retrieve(question, chunks, vectors, TOP_K)
        contexts = [
            {"text": text, "source": source, "page": page} for source, page, text, _ in retrieved
        ]
        if retrieval_only:
            return {"answer": "", "contexts": contexts, "citations": []}

        from answerer import answer

        text, citations = answer(question, retrieved)
        return {
            "answer": text,
            "contexts": contexts,
            "citations": [
                {"quote": c["quote"], "source": c["file"], "page": c["page"]} for c in citations
            ],
        }

    return ask


def main() -> None:
    """Parse arguments and serve on localhost."""
    parser = argparse.ArgumentParser(description="HTTP bridge for AI-PDF")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="return contexts without calling the LLM"
    )
    args = parser.parse_args()
    ask = build_ask(args.retrieval_only)
    serve(ask, args.port)


if __name__ == "__main__":
    main()
