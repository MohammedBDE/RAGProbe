"""Reading and writing runs."""

from __future__ import annotations

import os
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.exc import DatabaseError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from ragprobe.errors import StorageError
from ragprobe.storage.records import ResultRecord, RunData, RunInfo, RunStatus, ScoreRecord
from ragprobe.storage.tables import (
    SCHEMA_VERSION,
    Base,
    JudgeCacheRow,
    JudgeCheckRow,
    ResultRow,
    RunRow,
    ScoreRow,
)


def home_dir() -> Path:
    """Directory for the database and run folders: ``$RAGPROBE_HOME`` or ``./.ragprobe``."""
    return Path(os.environ.get("RAGPROBE_HOME") or ".ragprobe")


class Storage:
    """SQLite storage. Every method uses its own session, so it can be shared by threads."""

    def __init__(self, home: Path | None = None) -> None:
        self.home = home or home_dir()
        self.home.mkdir(parents=True, exist_ok=True)
        path = self.home / "ragprobe.db"
        self._engine = create_engine(f"sqlite:///{path}", connect_args={"timeout": 30})
        event.listen(self._engine, "connect", _configure_connection)
        try:
            self._check_version(path)
            Base.metadata.create_all(self._engine)
        except DatabaseError as exc:
            self._engine.dispose()
            raise StorageError(f"Cannot open the database {path}: {exc.orig}") from exc
        self._session: sessionmaker[Session] = sessionmaker(self._engine)

    def close(self) -> None:
        """Release database connections."""
        self._engine.dispose()

    def new_run_id(self, target_name: str) -> str:
        """Create a readable, sortable and unique run id."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{target_name}-{secrets.token_hex(2)}"

    def run_dir(self, run_id: str) -> Path:
        """Folder for a run's raw outputs and logs."""
        return self.home / "runs" / run_id

    def create_run(self, info: RunInfo) -> None:
        """Insert a new run."""
        with self._session.begin() as session:
            session.add(RunRow(**info.model_dump()))

    def finish_run(self, run_id: str, status: RunStatus, error: str | None = None) -> None:
        """Record how a run ended."""
        with self._session.begin() as session:
            row = session.get(RunRow, run_id)
            if row is None:
                raise StorageError(f"Run not found: {run_id}")
            row.status = status
            row.error = error
            row.finished_at = datetime.now(UTC)

    def add_result(self, run_id: str, result: ResultRecord) -> None:
        """Store the target's answer to one question, with any scores it already has."""
        values = result.model_dump(mode="json", exclude={"scores"})
        with self._session.begin() as session:
            session.add(
                ResultRow(run_id=run_id, **values, scores=[_score_row(s) for s in result.scores])
            )

    def add_scores(self, run_id: str, question_id: str, scores: list[ScoreRecord]) -> None:
        """Attach scores to a stored result."""
        with self._session.begin() as session:
            result_id = session.scalar(
                select(ResultRow.id).where(
                    ResultRow.run_id == run_id, ResultRow.question_id == question_id
                )
            )
            if result_id is None:
                raise StorageError(f"Run {run_id} has no question '{question_id}'")
            for score in scores:
                row = _score_row(score)
                row.result_id = result_id
                session.add(row)

    def list_runs(self) -> list[RunInfo]:
        """Return all runs, newest first."""
        with self._session() as session:
            rows = session.scalars(select(RunRow).order_by(RunRow.started_at.desc(), RunRow.id))
            return [RunInfo.model_validate(row) for row in rows]

    def load_run(self, run_id: str) -> RunData:
        """Load a run with all results and scores. Any unambiguous id prefix works."""
        with self._session() as session:
            row = session.get(RunRow, run_id) or self._find_by_prefix(session, run_id)
            results = session.scalars(
                select(ResultRow)
                .where(ResultRow.run_id == row.id)
                .order_by(ResultRow.question_id)
                .options(selectinload(ResultRow.scores))
            )
            return RunData(
                run=RunInfo.model_validate(row),
                results=[ResultRecord.model_validate(result) for result in results],
            )

    def get_cached_reply(self, key: str) -> tuple[dict[str, Any], int, int] | None:
        """Return ``(response, input_tokens, output_tokens)`` of a cached judge reply."""
        with self._session() as session:
            row = session.get(JudgeCacheRow, key)
            return (row.response, row.input_tokens, row.output_tokens) if row else None

    def cache_reply(
        self, key: str, response: dict[str, Any], input_tokens: int, output_tokens: int
    ) -> None:
        """Cache a judge reply. The first writer wins when threads race."""
        statement = sqlite_insert(JudgeCacheRow).values(
            key=key,
            response=response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            created_at=datetime.now(UTC),
        )
        with self._session.begin() as session:
            session.execute(statement.on_conflict_do_nothing())

    def add_judge_check(self, **values: Any) -> None:  # noqa: ANN401 - column values
        """Store the outcome of a judge reliability check."""
        with self._session.begin() as session:
            session.add(JudgeCheckRow(created_at=datetime.now(UTC), **values))

    def latest_judge_check(self, judge_model: str, prompt_version: str) -> dict[str, Any] | None:
        """Return the newest check of exactly this judge and prompt version."""
        with self._session() as session:
            row = session.scalar(
                select(JudgeCheckRow)
                .where(
                    JudgeCheckRow.judge_model == judge_model,
                    JudgeCheckRow.judge_prompt_version == prompt_version,
                )
                .order_by(JudgeCheckRow.id.desc())
                .limit(1)
            )
            if row is None:
                return None
            return {"n": row.n, "accuracy": row.accuracy, "kappa": row.kappa, **row.details}

    def _find_by_prefix(self, session: Session, prefix: str) -> RunRow:
        matches = list(
            session.scalars(
                select(RunRow)
                .where(func.substr(RunRow.id, 1, len(prefix)) == prefix)
                .order_by(RunRow.id)
                .limit(6)
            )
        )
        if not prefix or not matches:
            raise StorageError(f"Run not found: '{prefix}'. List runs with: ragprobe runs")
        if len(matches) > 1:
            options = ", ".join(row.id for row in matches[:5])
            raise StorageError(f"'{prefix}' matches several runs: {options}")
        return matches[0]

    def _check_version(self, path: Path) -> None:
        with self._engine.connect() as connection:
            version = connection.exec_driver_sql("PRAGMA user_version").scalar_one()
            if version == 0:
                connection.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
                connection.commit()
            elif version != SCHEMA_VERSION:
                raise StorageError(
                    f"{path} uses database schema {version}, but this version of RAGProbe needs "
                    f"{SCHEMA_VERSION}. Move the file away or set RAGPROBE_HOME to a new folder."
                )


def _configure_connection(connection: DBAPIConnection, _record: object) -> None:
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys = ON")
    cursor.execute("PRAGMA journal_mode = WAL")
    cursor.close()


def _score_row(score: ScoreRecord) -> ScoreRow:
    return ScoreRow(**score.model_dump(mode="json"))
