from __future__ import annotations

import math
import re
import sqlite3
import struct
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path

import sqlite_vec

from localmem.domain.errors import (
    EmbeddingDriftError,
    ExtensionLoadError,
    SemanticConflictError,
    StorageIntegrityError,
)
from localmem.domain.models import (
    AuditAction,
    AuditEvent,
    DecisionAction,
    IngestionJob,
    JobStatus,
    MemoryCategory,
    MemoryRecord,
    MemoryStatus,
    StorageStats,
    ValidatedDecision,
    compute_content_hash,
)

SCHEMA_VERSION = "1"
_FTS_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _pack_embedding(embedding: Sequence[float], expected_dim: int) -> bytes:
    if len(embedding) != expected_dim:
        raise EmbeddingDriftError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {len(embedding)}."
        )
    for idx, val in enumerate(embedding):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float at embedding index {idx}: {val!r}")
    return struct.pack(f"<{expected_dim}f", *embedding)


def _sanitize_fts_query(query: str) -> str:
    """Escape raw user text so FTS5 operators (C++, -, :, ?) never trigger syntax errors."""
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


class SQLiteMemoryStore:
    """Thread-safe SQLite + WAL + sqlite-vec (metadata-filtered) + FTS5 storage adapter."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        embed_model: str,
        embed_dim: int,
        busy_timeout_ms: int = 5000,
    ) -> None:
        if not isinstance(embed_dim, int) or isinstance(embed_dim, bool) or embed_dim <= 0:
            raise ValueError(f"embed_dim must be a positive integer, got {embed_dim!r}")
        if not embed_model.strip():
            raise ValueError("embed_model must not be empty")

        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.embed_model = embed_model.strip()
        self.embed_dim = embed_dim
        self.busy_timeout_ms = busy_timeout_ms
        self._write_lock = threading.Lock()
        self._conn = self._open_connection()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row

        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
        except Exception as exc:
            conn.close()
            raise ExtensionLoadError(f"Failed to load sqlite-vec extension: {exc}") from exc
        finally:
            try:
                conn.enable_load_extension(False)
            except Exception:
                pass

        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms};")
        if str(self.db_path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteMemoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def initialize(self) -> None:
        """Apply base schema migration and enforce embedding model/dimension invariants."""
        migration_sql = (
            files("localmem.adapters.storage.migrations")
            .joinpath("001_init.sql")
            .read_text(encoding="utf-8")
        )
        rendered_sql = migration_sql.replace("{{EMBED_DIM}}", str(self.embed_dim))

        with self._write_lock:
            self._conn.executescript(rendered_sql)

        with self._write_tx() as conn:
            meta = {
                row["key"]: row["value"]
                for row in conn.execute("SELECT key, value FROM system_meta").fetchall()
            }
            if not meta:
                conn.executemany(
                    "INSERT INTO system_meta(key, value) VALUES (?, ?)",
                    [
                        ("schema_version", SCHEMA_VERSION),
                        ("embed_model", self.embed_model),
                        ("embed_dim", str(self.embed_dim)),
                    ],
                )
                return

            stored_model = meta.get("embed_model")
            stored_dim = meta.get("embed_dim")
            if stored_model != self.embed_model or stored_dim != str(self.embed_dim):
                raise EmbeddingDriftError(
                    f"Embedding space mismatch: DB initialized with model='{stored_model}' "
                    f"(dim={stored_dim}), current config is model='{self.embed_model}' "
                    f"(dim={self.embed_dim}). Reindex before continuing."
                )

    def check_fts_integrity(self) -> None:
        """Run SQLite FTS5 built-in integrity check."""
        self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('integrity-check');")

    # ------------------------------------------------------------------
    # Row mappers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            agent_id=str(row["agent_id"]),
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
            evidence=str(row["evidence"]),
            category=MemoryCategory(row["category"]),
            slot_key=row["slot_key"],
            is_single_slot=bool(row["is_single_slot"]),
            status=MemoryStatus(row["status"]),
            version=int(row["version"]),
            superseded_by=row["superseded_by"],
            confidence=float(row["confidence"]),
            recorded_at=_parse_iso(row["recorded_at"]),
            updated_at=_parse_iso(row["updated_at"]),
            valid_from=_parse_iso(row["valid_from"]) if row["valid_from"] else None,
            valid_to=_parse_iso(row["valid_to"]) if row["valid_to"] else None,
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> IngestionJob:
        return IngestionJob(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            agent_id=str(row["agent_id"]),
            idempotency_key=row["idempotency_key"],
            raw_message=str(row["raw_message"]),
            status=JobStatus(row["status"]),
            attempts=int(row["attempts"]),
            last_error=row["last_error"],
            created_at=_parse_iso(row["created_at"]),
            updated_at=_parse_iso(row["updated_at"]),
        )

    @staticmethod
    def _row_to_audit(row: sqlite3.Row) -> AuditEvent:
        return AuditEvent(
            id=int(row["id"]),
            memory_id=int(row["memory_id"]),
            previous_memory_id=row["previous_memory_id"],
            user_id=str(row["user_id"]),
            action=AuditAction(row["action"]),
            old_content=row["old_content"],
            new_content=row["new_content"],
            reason=row["reason"],
            source_message_hash=row["source_message_hash"],
            model_used=str(row["model_used"]),
            created_at=_parse_iso(row["created_at"]),
        )

    # ------------------------------------------------------------------
    # Write Path (OCC + Atomic CRUD + Privacy FORGET)
    # ------------------------------------------------------------------

    def get_active_by_slot(
        self, user_id: str, agent_id: str, slot_key: str
    ) -> MemoryRecord | None:
        row = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE user_id = ? AND agent_id = ? AND slot_key = ?
              AND is_single_slot = 1 AND status = 'active'
            """,
            (user_id, agent_id, slot_key),
        ).fetchone()
        return self._row_to_memory(row) if row else None

    def apply_mutation(
        self,
        *,
        user_id: str,
        agent_id: str,
        decision: ValidatedDecision,
        embedding: Sequence[float] | None,
        model_used: str,
        source_message_hash: str | None = None,
    ) -> MemoryRecord | None:
        """Persist a guardrail-approved ADD/SUPERSEDE/NOOP atomically with OCC verification."""
        now = _utc_now_iso()
        action = decision.action
        valid_from_iso = decision.valid_from.isoformat() if decision.valid_from else None

        packed_vec: bytes | None = None
        if action in (DecisionAction.ADD, DecisionAction.SUPERSEDE):
            if embedding is None:
                raise ValueError(f"Action {action} requires a non-null embedding vector.")
            if not decision.content:
                raise StorageIntegrityError(f"Action {action} requires non-empty content.")
            packed_vec = _pack_embedding(embedding, self.embed_dim)

        with self._write_tx() as conn:
            if action == DecisionAction.NOOP:
                if decision.target_id is not None:
                    row = conn.execute(
                        """
                        SELECT * FROM memories
                        WHERE id = ? AND user_id = ? AND agent_id = ? AND status = 'active'
                        """,
                        (decision.target_id, user_id, agent_id),
                    ).fetchone()
                    if row is not None:
                        conn.execute(
                            """
                            INSERT INTO memory_audit_log(
                                memory_id, previous_memory_id, user_id, action,
                                old_content, new_content, reason, source_message_hash,
                                model_used, created_at
                            ) VALUES (?, NULL, ?, 'NOOP', ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                decision.target_id,
                                user_id,
                                row["content"],
                                row["content"],
                                decision.reason,
                                source_message_hash,
                                model_used,
                                now,
                            ),
                        )
                        return self._row_to_memory(row)
                return None

            if action == DecisionAction.ADD:
                assert decision.content is not None and packed_vec is not None
                if decision.is_single_slot and decision.slot_key is not None:
                    existing_slot = conn.execute(
                        """
                        SELECT id, version FROM memories
                        WHERE user_id = ? AND agent_id = ? AND slot_key = ?
                          AND is_single_slot = 1 AND status = 'active'
                        """,
                        (user_id, agent_id, decision.slot_key),
                    ).fetchone()
                    if existing_slot is not None:
                        raise SemanticConflictError(
                            f"Concurrent single-slot insert detected for slot_key='{decision.slot_key}' "
                            f"(active memory_id={existing_slot['id']}). Retry resolution."
                        )

                cur = conn.execute(
                    """
                    INSERT INTO memories(
                        user_id, agent_id, content, content_hash, evidence,
                        category, slot_key, is_single_slot, status, version,
                        confidence, recorded_at, updated_at, valid_from, valid_to
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?, ?, NULL)
                    """,
                    (
                        user_id,
                        agent_id,
                        decision.content,
                        compute_content_hash(decision.content),
                        decision.evidence,
                        decision.category.value,
                        decision.slot_key,
                        int(decision.is_single_slot),
                        decision.confidence,
                        now,
                        now,
                        valid_from_iso,
                    ),
                )
                assert cur.lastrowid is not None
                new_id = int(cur.lastrowid)
                conn.execute(
                    """
                    INSERT INTO memories_vec(memory_id, user_id, agent_id, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (new_id, user_id, agent_id, packed_vec),
                )
                conn.execute(
                    """
                    INSERT INTO memory_audit_log(
                        memory_id, previous_memory_id, user_id, action,
                        old_content, new_content, reason, source_message_hash,
                        model_used, created_at
                    ) VALUES (?, NULL, ?, 'ADD', NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        user_id,
                        decision.content,
                        decision.reason,
                        source_message_hash,
                        model_used,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM memories WHERE id = ?", (new_id,)).fetchone()
                return self._row_to_memory(row)

            # SUPERSEDE with Optimistic Concurrency Control (OCC)
            if decision.target_id is None or decision.expected_version is None:
                raise StorageIntegrityError("SUPERSEDE requires target_id and expected_version.")
            assert decision.content is not None and packed_vec is not None

            old_row = conn.execute(
                """
                SELECT * FROM memories
                WHERE id = ? AND user_id = ? AND agent_id = ?
                """,
                (decision.target_id, user_id, agent_id),
            ).fetchone()
            if old_row is None:
                raise StorageIntegrityError(
                    f"Target memory {decision.target_id} does not exist in scope."
                )
            if (
                old_row["status"] != MemoryStatus.ACTIVE.value
                or int(old_row["version"]) != decision.expected_version
            ):
                raise SemanticConflictError(
                    f"OCC conflict on memory {decision.target_id}: expected active "
                    f"version={decision.expected_version}, found status='{old_row['status']}', "
                    f"version={old_row['version']}."
                )

            upd = conn.execute(
                """
                UPDATE memories
                SET status = 'superseded', valid_to = ?, updated_at = ?, version = version + 1
                WHERE id = ? AND user_id = ? AND agent_id = ?
                  AND status = 'active' AND version = ?
                """,
                (
                    now,
                    now,
                    decision.target_id,
                    user_id,
                    agent_id,
                    decision.expected_version,
                ),
            )
            if upd.rowcount != 1:
                raise SemanticConflictError(
                    f"Concurrent modification while superseding memory {decision.target_id}."
                )

            conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (decision.target_id,))

            cur = conn.execute(
                """
                INSERT INTO memories(
                    user_id, agent_id, content, content_hash, evidence,
                    category, slot_key, is_single_slot, status, version,
                    confidence, recorded_at, updated_at, valid_from, valid_to
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?, ?, NULL)
                """,
                (
                    user_id,
                    agent_id,
                    decision.content,
                    compute_content_hash(decision.content),
                    decision.evidence,
                    decision.category.value,
                    decision.slot_key,
                    int(decision.is_single_slot),
                    decision.confidence,
                    now,
                    now,
                    valid_from_iso,
                ),
            )
            assert cur.lastrowid is not None
            new_id = int(cur.lastrowid)

            conn.execute(
                "UPDATE memories SET superseded_by = ? WHERE id = ?",
                (new_id, decision.target_id),
            )
            conn.execute(
                """
                INSERT INTO memories_vec(memory_id, user_id, agent_id, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (new_id, user_id, agent_id, packed_vec),
            )
            conn.execute(
                """
                INSERT INTO memory_audit_log(
                    memory_id, previous_memory_id, user_id, action,
                    old_content, new_content, reason, source_message_hash,
                    model_used, created_at
                ) VALUES (?, ?, ?, 'SUPERSEDE', ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id,
                    decision.target_id,
                    user_id,
                    old_row["content"],
                    decision.content,
                    decision.reason,
                    source_message_hash,
                    model_used,
                    now,
                ),
            )
            new_row = conn.execute("SELECT * FROM memories WHERE id = ?", (new_id,)).fetchone()
            return self._row_to_memory(new_row)

    def forget(
        self,
        *,
        user_id: str,
        agent_id: str,
        memory_id: int,
        reason: str = "explicit_user_forget",
    ) -> bool:
        """Deterministic privacy deletion: scrubs text from memories, FTS5, vec0, and audit."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT id FROM memories
                WHERE id = ? AND user_id = ? AND agent_id = ? AND status != 'deleted'
                """,
                (memory_id, user_id, agent_id),
            ).fetchone()
            if row is None:
                return False

            conn.execute(
                """
                UPDATE memories
                SET status = 'deleted', content = '', content_hash = '', evidence = '',
                    valid_to = ?, updated_at = ?, version = version + 1
                WHERE id = ?
                """,
                (now, now, memory_id),
            )
            conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (memory_id,))
            conn.execute(
                """
                UPDATE memory_audit_log
                SET old_content = NULL, new_content = NULL
                WHERE memory_id = ? AND user_id = ?
                """,
                (memory_id, user_id),
            )
            conn.execute(
                """
                UPDATE memory_audit_log
                SET old_content = NULL
                WHERE previous_memory_id = ? AND user_id = ?
                """,
                (memory_id, user_id),
            )
            conn.execute(
                """
                INSERT INTO memory_audit_log(
                    memory_id, previous_memory_id, user_id, action,
                    old_content, new_content, reason, source_message_hash,
                    model_used, created_at
                ) VALUES (?, ?, ?, 'FORGET', NULL, NULL, ?, NULL, 'deterministic:user', ?)
                """,
                (memory_id, memory_id, user_id, reason, now),
            )
            return True

    # ------------------------------------------------------------------
    # Read Path (100% Read-Only)
    # ------------------------------------------------------------------

    def search_vector(
        self,
        *,
        user_id: str,
        agent_id: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[tuple[MemoryRecord, float]]:
        """Return (MemoryRecord, cosine_distance) filtered by tenant inside vec0 KNN."""
        if top_k <= 0:
            return []
        packed_query = _pack_embedding(query_embedding, self.embed_dim)

        rows = self._conn.execute(
            """
            SELECT m.*, v.distance
            FROM (
                SELECT memory_id, distance
                FROM memories_vec
                WHERE embedding MATCH ?
                  AND k = ?
                  AND user_id = ?
                  AND agent_id = ?
            ) v
            JOIN memories m ON m.id = v.memory_id
            WHERE m.user_id = ? AND m.agent_id = ? AND m.status = 'active'
            ORDER BY v.distance ASC
            """,
            (packed_query, top_k, user_id, agent_id, user_id, agent_id),
        ).fetchall()
        return [(self._row_to_memory(row), float(row["distance"])) for row in rows]

    def search_fts(
        self,
        *,
        user_id: str,
        agent_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[MemoryRecord, float]]:
        """Return (MemoryRecord, bm25_score) pairs ordered best-first (more negative = better)."""
        if top_k <= 0:
            return []
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        rows = self._conn.execute(
            """
            SELECT m.*, bm25(memories_fts) AS rank
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ?
              AND m.user_id = ?
              AND m.agent_id = ?
              AND m.status = 'active'
            ORDER BY rank ASC
            LIMIT ?
            """,
            (fts_query, user_id, agent_id, top_k),
        ).fetchall()
        return [(self._row_to_memory(row), float(row["rank"])) for row in rows]

    def get_history(self, user_id: str, *, limit: int = 50) -> list[AuditEvent]:
        rows = self._conn.execute(
            """
            SELECT * FROM memory_audit_log
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
        return [self._row_to_audit(row) for row in rows]

    def get_stats(self) -> StorageStats:
        mem_counts = {
            row["status"]: int(row["cnt"])
            for row in self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM memories GROUP BY status"
            ).fetchall()
        }
        job_counts = {
            row["status"]: int(row["cnt"])
            for row in self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM ingestion_jobs GROUP BY status"
            ).fetchall()
        }
        meta = {
            row["key"]: str(row["value"])
            for row in self._conn.execute("SELECT key, value FROM system_meta").fetchall()
        }
        return StorageStats(
            active_memories=mem_counts.get("active", 0),
            superseded_memories=mem_counts.get("superseded", 0),
            deleted_memories=mem_counts.get("deleted", 0),
            pending_jobs=job_counts.get("pending", 0),
            processing_jobs=job_counts.get("processing", 0),
            dead_letter_jobs=job_counts.get("dead_letter", 0),
            embed_model=meta.get("embed_model", self.embed_model),
            embed_dim=int(meta.get("embed_dim", str(self.embed_dim))),
            schema_version=meta.get("schema_version", SCHEMA_VERSION),
        )

    # ------------------------------------------------------------------
    # Persistent Local Ingestion Queue
    # ------------------------------------------------------------------

    def enqueue_job(
        self,
        *,
        user_id: str,
        agent_id: str,
        raw_message: str,
        idempotency_key: str | None = None,
    ) -> int:
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT id FROM ingestion_jobs WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return int(existing["id"])

            cur = conn.execute(
                """
                INSERT INTO ingestion_jobs(
                    user_id, agent_id, idempotency_key, raw_message,
                    status, attempts, last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', 0, NULL, ?, ?)
                """,
                (user_id, agent_id, idempotency_key, raw_message, now, now),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def claim_next_job(self, *, max_attempts: int = 3) -> IngestionJob | None:
        now = _utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT * FROM ingestion_jobs
                WHERE status = 'pending' AND attempts < ?
                ORDER BY id ASC
                LIMIT 1
                """,
                (max_attempts,),
            ).fetchone()
            if row is None:
                return None
            job_id = int(row["id"])
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'processing', attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (now, job_id),
            )
            updated = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return self._row_to_job(updated)

    def mark_job_done(self, job_id: int, *, scrub_payload: bool = True) -> None:
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if scrub_payload:
                conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'done', raw_message = '', last_error = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'done', last_error = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, job_id),
                )

    def mark_job_failed(
        self, job_id: int, error: str, *, max_attempts: int = 3
    ) -> JobStatus:
        now = _utc_now_iso()
        truncated_error = error[:2000]
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT attempts FROM ingestion_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise StorageIntegrityError(f"Job {job_id} does not exist.")
            next_status = (
                JobStatus.DEAD_LETTER
                if int(row["attempts"]) >= max_attempts
                else JobStatus.PENDING
            )
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = ?, last_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_status.value, truncated_error, now, job_id),
            )
            return next_status

    def requeue_stale_jobs(
        self, *, older_than_seconds: int = 300, max_attempts: int = 3
    ) -> int:
        """Recover jobs left in 'processing' after an abrupt worker crash."""
        cutoff = (datetime.now(UTC) - timedelta(seconds=older_than_seconds)).isoformat()
        now = _utc_now_iso()
        with self._write_tx() as conn:
            dead_cur = conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'dead_letter', last_error = 'stale_processing_timeout', updated_at = ?
                WHERE status = 'processing' AND updated_at < ? AND attempts >= ?
                """,
                (now, cutoff, max_attempts),
            )
            pending_cur = conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'pending', updated_at = ?
                WHERE status = 'processing' AND updated_at < ? AND attempts < ?
                """,
                (now, cutoff, max_attempts),
            )
            return int(dead_cur.rowcount + pending_cur.rowcount)
