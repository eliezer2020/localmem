from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from localmem.domain.models import (
    AuditEvent,
    ExtractedFact,
    IngestionJob,
    JobStatus,
    MemoryDecision,
    MemoryRecord,
    StorageStats,
    ValidatedDecision,
)


@runtime_checkable
class EmbedderPort(Protocol):
    """Port for local or compatible embedding providers (e.g. Ollama granite-embedding)."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed(self, text: str) -> list[float]:
        """Generate a single dense vector. Must fail explicitly instead of truncating silently."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate vectors for multiple texts preserving input order."""
        ...


@runtime_checkable
class MemoryExtractorPort(Protocol):
    """Port for semantic extraction and CRUD proposal (Ollama default, LangMem optional baseline)."""

    @property
    def model_name(self) -> str: ...

    def extract_facts(
        self,
        message: str,
        *,
        reference_time: datetime | None = None,
    ) -> list[ExtractedFact]:
        """Extract atomic facts with verbatim evidence and durability classification."""
        ...

    def propose_decision(
        self,
        *,
        fact: ExtractedFact,
        candidates: Sequence[MemoryRecord],
        slot_match: MemoryRecord | None = None,
    ) -> MemoryDecision:
        """Propose an ADD, SUPERSEDE, or NOOP operation against active candidate memories."""
        ...


@runtime_checkable
class MemoryStorePort(Protocol):
    """Port for transactional memory persistence, hybrid retrieval, and local ingestion queue."""

    def initialize(self) -> None: ...

    def close(self) -> None: ...

    def get_active_by_slot(
        self, user_id: str, agent_id: str, slot_key: str
    ) -> MemoryRecord | None: ...

    def apply_mutation(
        self,
        *,
        user_id: str,
        agent_id: str,
        decision: ValidatedDecision,
        embedding: Sequence[float] | None,
        model_used: str,
        source_message_hash: str | None = None,
    ) -> MemoryRecord | None: ...

    def forget(
        self,
        *,
        user_id: str,
        agent_id: str,
        memory_id: int,
        reason: str = "explicit_user_forget",
    ) -> bool: ...

    def search_vector(
        self,
        *,
        user_id: str,
        agent_id: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[tuple[MemoryRecord, float]]: ...

    def search_fts(
        self,
        *,
        user_id: str,
        agent_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[MemoryRecord, float]]: ...

    def get_history(self, user_id: str, *, limit: int = 50) -> list[AuditEvent]: ...

    def get_stats(self) -> StorageStats: ...

    def enqueue_job(
        self,
        *,
        user_id: str,
        agent_id: str,
        raw_message: str,
        idempotency_key: str | None = None,
    ) -> int: ...

    def claim_next_job(self, *, max_attempts: int = 3) -> IngestionJob | None: ...

    def mark_job_done(self, job_id: int, *, scrub_payload: bool = True) -> None: ...

    def mark_job_failed(
        self, job_id: int, error: str, *, max_attempts: int = 3
    ) -> JobStatus: ...

    def requeue_stale_jobs(
        self, *, older_than_seconds: int = 300, max_attempts: int = 3
    ) -> int: ...
