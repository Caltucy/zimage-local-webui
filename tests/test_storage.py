from datetime import datetime, timedelta, timezone
import json
import sqlite3

from app.storage import Database


def test_session_lifecycle(workspace_tmp_path):
    database = Database(workspace_tmp_path / "zimage.db")
    database.initialize()
    now = datetime(2026, 7, 16, tzinfo=timezone.utc)

    database.create_session("token-hash", now + timedelta(hours=12))

    assert database.session_is_valid("token-hash", now)
    assert not database.session_is_valid("token-hash", now + timedelta(hours=13))
    database.delete_session("token-hash")
    assert not database.session_is_valid("token-hash", now)


def test_jobs_are_fifo_and_running_jobs_become_interrupted(workspace_tmp_path):
    database = Database(workspace_tmp_path / "zimage.db")
    database.initialize()
    first = database.create_job("text", {"prompt": "first"}, "job-1")
    second = database.create_job("text", {"prompt": "second"}, "job-2")

    assert first["status"] == "queued"
    assert [job["id"] for job in database.queued_jobs()] == ["job-1", "job-2"]

    database.update_job("job-1", status="running", progress_current=1, progress_total=9)
    database.interrupt_running_jobs()

    assert database.get_job("job-1")["status"] == "interrupted"
    assert database.get_job("job-2")["status"] == "queued"


def test_delete_job_returns_its_directory(workspace_tmp_path):
    database = Database(workspace_tmp_path / "zimage.db")
    database.initialize()
    database.create_job("inpaint", {"prompt": "replace cup"}, "job-3")
    database.update_job("job-3", directory="jobs/job-3")

    assert database.delete_job("job-3") == "jobs/job-3"
    assert database.get_job("job-3") is None


def test_new_database_accepts_pose_jobs(workspace_tmp_path):
    database = Database(workspace_tmp_path / "zimage.db")
    database.initialize()

    pose = database.create_job("pose", {"prompt": "standing"}, "job-pose")

    assert pose["kind"] == "pose"


def test_initialize_migrates_legacy_job_kinds_without_losing_rows(workspace_tmp_path):
    path = workspace_tmp_path / "legacy.db"
    now = datetime(2026, 7, 16, tzinfo=timezone.utc).isoformat()
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE sessions (
                token_hash TEXT PRIMARY KEY,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL CHECK(kind IN ('text', 'inpaint')),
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
            );
            """
        )
        connection.execute("INSERT INTO sessions VALUES (?, ?, ?)", ("token", now, now))
        for job_id, kind in (("job-text", "text"), ("job-inpaint", "inpaint")):
            connection.execute(
                "INSERT INTO jobs(id, kind, status, params_json, created_at, updated_at) "
                "VALUES (?, ?, 'succeeded', ?, ?, ?)",
                (job_id, kind, json.dumps({"prompt": kind}), now, now),
            )

    database = Database(path)
    database.initialize()
    database.initialize()
    outpaint = database.create_job("outpaint", {"prompt": "extend"}, "job-outpaint")
    pose = database.create_job("pose", {"prompt": "standing"}, "job-pose")

    assert {job["id"] for job in database.list_jobs()} == {
        "job-text",
        "job-inpaint",
        "job-outpaint",
        "job-pose",
    }
    assert outpaint["kind"] == "outpaint"
    assert pose["kind"] == "pose"
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
