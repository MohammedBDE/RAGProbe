"""Run the demo app: ``python -m ragprobe.demo`` serves HTTP, ``--stdin`` answers once."""

from __future__ import annotations

import argparse
import json
import sys


def main() -> None:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description="RAGProbe demo RAG app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--stdin", action="store_true", help="answer one question from stdin")
    args = parser.parse_args()

    if args.stdin:
        from ragprobe.demo.engine import ask

        question = sys.stdin.buffer.read().decode("utf-8")
        sys.stdout.buffer.write(json.dumps(ask(question), ensure_ascii=False).encode("utf-8"))
        return

    import uvicorn

    uvicorn.run("ragprobe.demo.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
