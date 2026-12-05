import hashlib
import json
import math
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from .paths import QUEUE, DataLayout, data_path


PREVIOUS_STAGE = {"running": "submitted", "downloading": "running", "verified": "downloading"}
AMBIGUOUS_SUBMISSION = "ambiguous_submission_manual_check"
METADATA_COLUMNS = {
    "pause_reason": "TEXT",
    "artifact_path": "TEXT",
    "artifact_sha256": "TEXT",
    "submission_not_attempted": "INTEGER NOT NULL DEFAULT 0",
    "execution_mode": "TEXT",
    "space_id": "INTEGER",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    input_hash TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    inputs_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','submitted','running','downloading','verified','paused')),
    provider_job_id TEXT,
    deadline REAL,
    paused_from TEXT CHECK (paused_from IN ('submitted','running','downloading')),
    updated_at REAL NOT NULL,
    UNIQUE (kind, provider_job_id),
    CHECK ((status = 'paused') = (paused_from IS NOT NULL)),
    CHECK ((status IN ('submitted','running','downloading')) = (deadline IS NOT NULL))
)
"""


@dataclass(frozen=True)
class Task:
    input_hash: str
    kind: str
    inputs_json: str
    status: str
    provider_job_id: str | None
    deadline: float | None
    paused_from: str | None
    updated_at: float
    pause_reason: str | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    submission_not_attempted: int = 0
    execution_mode: str | None = None
    space_id: int | None = None


def _deadline(now: float, timeout_seconds: float) -> float:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("超时秒数必须是有限正数。")
    return now + timeout_seconds


def _pause_expired(connection: sqlite3.Connection, now: float) -> int:
    return connection.execute("""
        UPDATE tasks SET paused_from = status, status = 'paused', deadline = NULL, updated_at = ?,
            pause_reason = CASE WHEN status = 'submitted' AND provider_job_id IS NULL THEN ? ELSE 'timeout' END
        WHERE deadline <= ?
    """, (now, AMBIGUOUS_SUBMISSION, now)).rowcount


class TaskQueue:
    def __init__(self, layout: DataLayout = DataLayout(), *, clock: Callable[[], float] = time.time):
        layout.at(QUEUE).mkdir(parents=True, exist_ok=True)
        self.path = layout.at(QUEUE, "tasks.sqlite3")
        self.clock = clock
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(SCHEMA)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(tasks)")}
            for name, declaration in METADATA_COLUMNS.items():
                if name not in columns:
                    connection.execute(f"ALTER TABLE tasks ADD COLUMN {name} {declaration}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        path = data_path(self.path)
        for suffix in ("-journal", "-wal", "-shm"):
            data_path(path.with_name(path.name + suffix))
        connection = sqlite3.connect(path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                connection.execute("PRAGMA temp_store = MEMORY")
                yield connection
        finally:
            connection.close()

    def enqueue(self, kind: str, inputs: dict) -> Task:
        if not isinstance(kind, str) or not kind.strip() or not isinstance(inputs, dict):
            raise ValueError("任务种类必须是非空字符串，输入必须是 JSON 对象。")
        inputs_json = json.dumps(inputs, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        identity = hashlib.sha256(f"{len(kind)}:{kind}{inputs_json}".encode("utf-8")).hexdigest()
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO tasks (input_hash, kind, inputs_json, status, updated_at) VALUES (?, ?, ?, 'pending', ?)
                ON CONFLICT (input_hash) DO NOTHING
            """, (identity, kind, inputs_json, self.clock()))
            return self._get(connection, identity)

    @staticmethod
    def _get(connection: sqlite3.Connection, input_hash: str) -> Task:
        row = connection.execute("SELECT * FROM tasks WHERE input_hash = ?", (input_hash,)).fetchone()
        if row is None:
            raise KeyError(input_hash)
        return Task(**dict(row))

    def get(self, input_hash: str) -> Task:
        with self._connect() as connection:
            return self._get(connection, input_hash)

    def list_tasks(self, *kinds: str) -> tuple[Task, ...]:
        parameters = ", ".join("?" for _ in kinds)
        with self._connect() as connection:
            rows = connection.execute(f"SELECT * FROM tasks WHERE kind IN ({parameters}) ORDER BY rowid", kinds)
            return tuple(Task(**dict(row)) for row in rows)

    def claim_submission(self, input_hash: str, *, timeout_seconds: float = 300,
                         execution_mode: str | None = None) -> bool:
        """Commit the claim before contacting a future provider using input_hash as its idempotency key."""
        now = self.clock()
        with self._connect() as connection:
            return connection.execute("""
                UPDATE tasks SET status = 'submitted', deadline = ?, updated_at = ?, execution_mode = ?,
                    submission_not_attempted = 0
                WHERE input_hash = ? AND status = 'pending' AND provider_job_id IS NULL
                    AND (execution_mode IS NULL OR execution_mode = ?)
            """, (_deadline(now, timeout_seconds), now, execution_mode, input_hash, execution_mode)).rowcount == 1

    def record_provider_job(self, input_hash: str, provider_job_id: str) -> bool:
        if not isinstance(provider_job_id, str) or not provider_job_id.strip():
            raise ValueError("服务端任务 ID 不能为空。")
        with self._connect() as connection:
            return connection.execute("""
                UPDATE tasks SET provider_job_id = ?, updated_at = ?
                WHERE input_hash = ? AND (
                    provider_job_id = ? OR (provider_job_id IS NULL AND (status = 'submitted' OR paused_from = 'submitted'))
                )
            """, (provider_job_id, self.clock(), input_hash, provider_job_id)).rowcount == 1

    def advance(self, input_hash: str, status: str, *, timeout_seconds: float = 300) -> bool:
        if status not in PREVIOUS_STAGE:
            raise ValueError("只允许推进到 running、downloading 或 verified。")
        now = self.clock()
        deadline = None if status == "verified" else _deadline(now, timeout_seconds)
        with self._connect() as connection:
            _pause_expired(connection, now)
            return connection.execute("""
                UPDATE tasks SET status = ?, deadline = ?, updated_at = ?, space_id = NULL
                WHERE input_hash = ? AND status = ? AND provider_job_id IS NOT NULL
            """, (status, deadline, now, input_hash, PREVIOUS_STAGE[status])).rowcount == 1

    def pause_expired(self) -> int:
        with self._connect() as connection:
            return _pause_expired(connection, self.clock())

    def pause(self, input_hash: str, reason: str, *, submission_not_attempted: bool = False,
              space_id: int | None = None) -> bool:
        with self._connect() as connection:
            return connection.execute("""
                UPDATE tasks SET paused_from = status, status = 'paused', deadline = NULL, updated_at = ?,
                    pause_reason = ?, space_id = ?,
                    submission_not_attempted = (? AND status = 'submitted' AND provider_job_id IS NULL)
                WHERE input_hash = ? AND status IN ('submitted', 'running', 'downloading')
            """, (self.clock(), reason, space_id, submission_not_attempted, input_hash)).rowcount == 1

    def prepare_artifact(self, input_hash: str, path: str, sha256: str) -> bool:
        with self._connect() as connection:
            return connection.execute("""
                UPDATE tasks SET artifact_path = ?, artifact_sha256 = ?, updated_at = ?
                WHERE input_hash = ? AND status = 'downloading'
                    AND (artifact_path IS NULL OR (artifact_path = ? AND artifact_sha256 = ?))
            """, (path, sha256, self.clock(), input_hash, path, sha256)).rowcount == 1

    def resume(self, input_hash: str, *, timeout_seconds: float = 300) -> bool:
        """Resume a known job, or release a gate that stopped before submission."""
        now = self.clock()
        with self._connect() as connection:
            return connection.execute("""
                UPDATE tasks SET status = CASE WHEN provider_job_id IS NULL THEN 'pending' ELSE paused_from END,
                    paused_from = NULL, deadline = CASE WHEN provider_job_id IS NOT NULL THEN ? END,
                    updated_at = ?, pause_reason = NULL, submission_not_attempted = 0
                WHERE input_hash = ? AND status = 'paused'
                    AND (provider_job_id IS NOT NULL OR submission_not_attempted)
            """, (_deadline(now, timeout_seconds), now, input_hash)).rowcount == 1
