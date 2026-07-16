from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


JOB_FIELDS = {
    "status",
    "progress_current",
    "progress_total",
    "phase",
    "error",
    "exit_code",
    "directory",
    "updated_at",
}

JOBS_SCHEMA = """
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK(kind IN ('text', 'inpaint', 'outpaint', 'pose')),
    status TEXT NOT NULL CHECK(status IN (
        'queued', 'running', 'succeeded', 'failed', 'cancelled', 'interrupted'
    )),
    params_json TEXT NOT NULL,
    progress_current INTEGER NOT NULL DEFAULT 0,
    progress_total INTEGER NOT NULL DEFAULT 0,
    phase TEXT NOT NULL DEFAULT 'queued',
    error TEXT,
    exit_code INTEGER,
    directory TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

JOB_COLUMNS = (
    "id, kind, status, params_json, progress_current, progress_total, phase, "
    "error, exit_code, directory, created_at, updated_at"
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            row = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'jobs'"
            ).fetchone()
            if row is None:
                connection.execute(JOBS_SCHEMA)
            elif "'pose'" not in row["sql"]:
                connection.executescript(
                    f"""
                    BEGIN IMMEDIATE;
                    ALTER TABLE jobs RENAME TO jobs_legacy;
                    {JOBS_SCHEMA};
                    INSERT INTO jobs ({JOB_COLUMNS})
                    SELECT {JOB_COLUMNS} FROM jobs_legacy;
                    DROP TABLE jobs_legacy;
                    COMMIT;
                """
                )

    def create_session(self, token_hash: str, expires_at: datetime) -> None:
        now = utc_now().isoformat()
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO sessions(token_hash, expires_at, created_at) VALUES (?, ?, ?)",
                (token_hash, expires_at.isoformat(), now),
            )

    def session_is_valid(self, token_hash: str, now: datetime) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT expires_at FROM sessions WHERE token_hash = ?", (token_hash,)
            ).fetchone()
        return bool(row and datetime.fromisoformat(row["expires_at"]) > now)

    def delete_session(self, token_hash: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def purge_expired_sessions(self, now: datetime) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (now.isoformat(),))

    def create_job(self, kind: str, params: dict[str, Any], job_id: str) -> dict[str, Any]:
        now = utc_now().isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs(id, kind, status, params_json, created_at, updated_at)
                VALUES (?, ?, 'queued', ?, ?, ?)
                """,
                (job_id, kind, json.dumps(params, ensure_ascii=False), now, now),
            )
        return self.get_job(job_id)

    def _job_dict(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        result = dict(row)
        result["params"] = json.loads(result.pop("params_json"))
        return result

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._job_dict(row)

    def list_jobs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._job_dict(row) for row in rows]

    def queued_jobs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at, rowid"
            ).fetchall()
        return [self._job_dict(row) for row in rows]

    def update_job(self, job_id: str, **changes: Any) -> dict[str, Any] | None:
        invalid = set(changes) - JOB_FIELDS
        if invalid:
            raise ValueError(f"Unsupported job fields: {sorted(invalid)}")
        if not changes:
            return self.get_job(job_id)
        changes.setdefault("updated_at", utc_now().isoformat())
        assignments = ", ".join(f"{field} = ?" for field in changes)
        values = list(changes.values()) + [job_id]
        with self._connect() as connection:
            connection.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", values)
        return self.get_job(job_id)

    def interrupt_running_jobs(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs SET status = 'interrupted', phase = 'interrupted', updated_at = ?
                WHERE status = 'running'
                """,
                (utc_now().isoformat(),),
            )

    def delete_job(self, job_id: str) -> str | None:
        job = self.get_job(job_id)
        if job is None:
            return None
        with self._connect() as connection:
            connection.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        return job["directory"]

    def delete_all_jobs(self) -> list[str]:
        jobs = self.list_jobs(limit=1_000_000)
        with self._connect() as connection:
            connection.execute("DELETE FROM jobs")
        return [job["directory"] for job in jobs if job["directory"]]
