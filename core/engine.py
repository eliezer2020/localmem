from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from localmem.adapters.providers.ollama import OllamaEmbedder, OllamaExtractor
from localmem.adapters.storage.sqlite_store import SQLiteMemoryStore
from localmem.config import LocalMemConfig
from localmem.core.gatekeeper import evaluate_message
from localmem.core.guardrails import GuardrailPolicy, validate_decision
from localmem.core.ranking import RankingConfig, RetrievalResult, rank_hybrid_results
from localmem.domain.errors import GuardrailViolationError, SemanticConflictError
from localmem.domain.models import (
    DEFAULT_SLOT_REGISTRY,
    AuditEvent,
    DecisionAction,
    ExtractedFact,
    FactDurability,
    MemoryDecision,
    MemoryRecord,
    SlotCardinality,
    SlotRegistry,
    StorageStats,
)
from localmem.domain.ports import EmbedderPort, MemoryExtractorPort, MemoryStorePort
from localmem.logging import configure_logging

logger = configure_logging()


class MemoryEngine:
    """Framework-free semantic memory orchestrator (Write Path with OCC + Read-Only Read Path)."""

    def __init__(
        self,
        *,
        store: MemoryStorePort,
        embedder: EmbedderPort,
        extractor: MemoryExtractorPort,
        config: LocalMemConfig | None = None,
        slot_registry: SlotRegistry = DEFAULT_SLOT_REGISTRY,
        guardrail_policy: GuardrailPolicy | None = None,
        ranking_config: RankingConfig | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.extractor = extractor
        self.config = config or LocalMemConfig()
        self.slot_registry = slot_registry
        self.guardrail_policy = guardrail_policy or GuardrailPolicy()
        self.ranking_config = ranking_config or RankingConfig(
            max_vector_distance=self.config.max_vector_distance
        )

    def initialize(self) -> None:
        self.store.initialize()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> MemoryEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Write Path (Synchronous & Durable Queue)
    # ------------------------------------------------------------------

    def add(
        self,
        message: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        reference_time: datetime | None = None,
    ) -> list[MemoryRecord]:
        """Process a message synchronously through Gatekeeper -> Extract -> Guardrails -> SQLite."""
        uid = user_id or self.config.default_user_id
        aid = agent_id or self.config.default_agent_id

        gate = evaluate_message(message)
        if not gate.should_process:
            logger.debug("Gatekeeper skipped message (%s)", gate.reason)
            return []

        facts = self.extractor.extract_facts(
            gate.normalized_message,
            reference_time=reference_time or datetime.now(UTC),
        )
        if not facts:
            return []

        persisted: list[MemoryRecord] = []
        for fact in facts:
            if fact.durability == FactDurability.EPHEMERAL:
                logger.debug("Skipped ephemeral fact: %s", fact.content)
                continue
            saved = self._ingest_single_fact(
                user_id=uid,
                agent_id=aid,
                source_message=gate.normalized_message,
                source_message_hash=gate.message_hash,
                fact=fact,
            )
            if saved is not None:
                persisted.append(saved)
        return persisted

    def _ingest_single_fact(
        self,
        *,
        user_id: str,
        agent_id: str,
        source_message: str,
        source_message_hash: str,
        fact: ExtractedFact,
    ) -> MemoryRecord | None:
        fact_vec = self.embedder.embed(fact.content)
        slot_def = self.slot_registry.resolve(fact.slot_key)
        canonical_single_slot = (
            slot_def.key
            if slot_def is not None and slot_def.cardinality == SlotCardinality.SINGLE
            else None
        )

        last_conflict: SemanticConflictError | None = None
        for attempt in range(self.config.max_occ_retries + 1):
            slot_match = (
                self.store.get_active_by_slot(user_id, agent_id, canonical_single_slot)
                if canonical_single_slot is not None
                else None
            )

            vec_hits = self.store.search_vector(
                user_id=user_id,
                agent_id=agent_id,
                query_embedding=fact_vec,
                top_k=self.config.candidate_vector_k,
            )
            fts_hits = self.store.search_fts(
                user_id=user_id,
                agent_id=agent_id,
                query=fact.content,
                top_k=self.config.candidate_fts_k,
            )

            candidates_by_id: dict[int, MemoryRecord] = {}
            for rec, dist in vec_hits:
                if dist <= self.config.max_vector_distance:
                    candidates_by_id[rec.id] = rec
            for rec, _ in fts_hits:
                candidates_by_id[rec.id] = rec

            candidates = list(candidates_by_id.values())

            # Fast path: 1 SLM call total when there are zero relevant candidates and no slot collision
            if not candidates and slot_match is None:
                proposal = MemoryDecision(
                    action=DecisionAction.ADD,
                    content=fact.content,
                    reason="fast_path_no_candidates",
                )
            else:
                proposal = self.extractor.propose_decision(
                    fact=fact,
                    candidates=candidates,
                    slot_match=slot_match,
                )

            try:
                validated = validate_decision(
                    user_id=user_id,
                    agent_id=agent_id,
                    source_message=source_message,
                    fact=fact,
                    decision=proposal,
                    candidates=candidates,
                    slot_match=slot_match,
                    slot_registry=self.slot_registry,
                    policy=self.guardrail_policy,
                )
            except GuardrailViolationError as exc:
                logger.warning("Guardrail rejected fact mutation: %s", exc)
                return None

            final_vec: list[float] | None = None
            if validated.action in (DecisionAction.ADD, DecisionAction.SUPERSEDE):
                assert validated.content is not None
                final_vec = (
                    fact_vec
                    if validated.content == fact.content
                    else self.embedder.embed(validated.content)
                )

            try:
                return self.store.apply_mutation(
                    user_id=user_id,
                    agent_id=agent_id,
                    decision=validated,
                    embedding=final_vec,
                    model_used=self.extractor.model_name,
                    source_message_hash=source_message_hash,
                )
            except SemanticConflictError as exc:
                last_conflict = exc
                logger.warning(
                    "OCC conflict on attempt %d/%d, retrying against fresh state: %s",
                    attempt + 1,
                    self.config.max_occ_retries + 1,
                    exc,
                )

        assert last_conflict is not None
        raise last_conflict

    def add_async(
        self,
        message: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> int:
        """Enqueue a message in SQLite for asynchronous worker processing (returns job_id)."""
        return self.store.enqueue_job(
            user_id=user_id or self.config.default_user_id,
            agent_id=agent_id or self.config.default_agent_id,
            raw_message=message,
            idempotency_key=idempotency_key,
        )

    def process_next_job(self) -> bool:
        """Claim and process a single queued ingestion job. Returns True if a job was processed."""
        job = self.store.claim_next_job(max_attempts=self.config.max_job_attempts)
        if job is None:
            return False
        try:
            self.add(
                job.raw_message,
                user_id=job.user_id,
                agent_id=job.agent_id,
                reference_time=job.created_at,
            )
            self.store.mark_job_done(job.id, scrub_payload=True)
        except Exception as exc:
            next_status = self.store.mark_job_failed(
                job.id,
                f"{type(exc).__name__}: {exc}",
                max_attempts=self.config.max_job_attempts,
            )
            logger.error("Job %d failed -> status=%s: %s", job.id, next_status.value, exc)
        return True

    def drain_queue(self, *, max_jobs: int = 100) -> int:
        """Process up to max_jobs pending items sequentially (useful for batch scripts/tests)."""
        processed = 0
        while processed < max_jobs and self.process_next_job():
            processed += 1
        return processed

    # ------------------------------------------------------------------
    # Read Path (100% Read-Only) & Explicit Deterministic Privacy Forget
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        top_k: int = 8,
        max_tokens: int | None = None,
    ) -> RetrievalResult:
        """Hybrid search (vec0 + FTS5 + RRF + temporal decay + token budget) with zero writes."""
        uid = user_id or self.config.default_user_id
        aid = agent_id or self.config.default_agent_id
        budget = max_tokens or self.config.default_max_tokens

        query_vec = self.embedder.embed(query)
        vec_hits = self.store.search_vector(
            user_id=uid,
            agent_id=aid,
            query_embedding=query_vec,
            top_k=max(top_k, 10),
        )
        fts_hits = self.store.search_fts(
            user_id=uid,
            agent_id=aid,
            query=query,
            top_k=max(top_k, 10),
        )
        return rank_hybrid_results(
            vector_hits=vec_hits,
            fts_hits=fts_hits,
            max_tokens=budget,
            top_k=top_k,
            config=self.ranking_config,
        )

    def forget(
        self,
        memory_id: int,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        reason: str = "explicit_user_forget",
    ) -> bool:
        """Deterministic privacy scrub across memories, FTS5, vec0, and audit history."""
        return self.store.forget(
            user_id=user_id or self.config.default_user_id,
            agent_id=agent_id or self.config.default_agent_id,
            memory_id=memory_id,
            reason=reason,
        )

    def history(self, *, user_id: str | None = None, limit: int = 50) -> list[AuditEvent]:
        return self.store.get_history(user_id or self.config.default_user_id, limit=limit)

    def stats(self) -> StorageStats:
        return self.store.get_stats()


class Memory(MemoryEngine):
    """Zero-boilerplate facade wiring SQLite + Ollama from LocalMemConfig."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        llm_model: str | None = None,
        embed_model: str | None = None,
        embed_dim: int | None = None,
        ollama_url: str | None = None,
        config: LocalMemConfig | None = None,
    ) -> None:
        base = config or LocalMemConfig()
        overrides: dict[str, object] = {}
        if db_path is not None:
            overrides["db_path"] = Path(db_path)
        if llm_model is not None:
            overrides["llm_model"] = llm_model
        if embed_model is not None:
            overrides["embed_model"] = embed_model
        if embed_dim is not None:
            overrides["embed_dim"] = embed_dim
        if ollama_url is not None:
            overrides["ollama_url"] = ollama_url

        resolved = base.model_copy(update=overrides) if overrides else base
        # Re-run strict_local validation if URL was overridden
        resolved = LocalMemConfig.model_validate(resolved.model_dump())

        store = SQLiteMemoryStore(
            resolved.db_path,
            embed_model=resolved.embed_model,
            embed_dim=resolved.embed_dim,
            busy_timeout_ms=resolved.busy_timeout_ms,
        )
        store.initialize()

        embedder = OllamaEmbedder(
            model=resolved.embed_model,
            dimensions=resolved.embed_dim,
            host=resolved.ollama_url,
            keep_alive=resolved.ollama_keep_alive,
            timeout=resolved.ollama_timeout_seconds,
        )
        extractor = OllamaExtractor(
            model=resolved.llm_model,
            host=resolved.ollama_url,
            keep_alive=resolved.ollama_keep_alive,
            timeout=resolved.ollama_timeout_seconds,
        )
        super().__init__(
            store=store,
            embedder=embedder,
            extractor=extractor,
            config=resolved,
        )
