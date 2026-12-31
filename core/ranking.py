from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from localmem.domain.models import MemoryRecord

TokenCounter = Callable[[str], int]
_LN2 = math.log(2.0)


def estimate_tokens(text: str) -> int:
    """Zero-dependency conservative token estimator tuned for mixed English/Spanish text."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 3.5))


@dataclass(frozen=True)
class RankingConfig:
    """Deterministic hyperparameters for hybrid RRF, temporal decay, and token budgeting."""

    rrf_k: int = 60
    vector_weight: float = 1.0
    fts_weight: float = 1.0
    max_vector_distance: float | None = 0.75
    half_life_days: float = 90.0
    decay_floor: float = 0.5
    per_item_overhead_tokens: int = 8

    def __post_init__(self) -> None:
        if self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {self.rrf_k}")
        if self.vector_weight < 0.0 or self.fts_weight < 0.0:
            raise ValueError("RRF weights must be non-negative")
        if self.half_life_days <= 0.0:
            raise ValueError(f"half_life_days must be positive, got {self.half_life_days}")
        if not (0.0 < self.decay_floor <= 1.0):
            raise ValueError(f"decay_floor must be in (0, 1], got {self.decay_floor}")
        if self.per_item_overhead_tokens < 0:
            raise ValueError("per_item_overhead_tokens must be non-negative")


class RankedMemory(BaseModel):
    """Retrieved memory annotated with retrieval relevance (distinct from factual confidence)."""

    model_config = ConfigDict(frozen=True)

    record: MemoryRecord
    relevance_score: float = Field(..., ge=0.0)
    rrf_score: float = Field(..., ge=0.0)
    decay_factor: float = Field(..., ge=0.0, le=1.0)
    vector_distance: float | None = None
    fts_bm25: float | None = None
    estimated_tokens: int = Field(..., ge=0)


class RetrievalResult(BaseModel):
    """Budgeted retrieval payload ready for SDK callers, prompts, or MCP JSON responses."""

    model_config = ConfigDict(frozen=True)

    items: tuple[RankedMemory, ...]
    total_candidates: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)
    truncated: bool

    def to_prompt_block(self) -> str:
        """Render a compact, auditable context block for LLM prompt injection."""
        if not self.items:
            return ""
        lines: list[str] = []
        for item in self.items:
            rec = item.record
            date_tag = (rec.valid_from or rec.recorded_at).strftime("%Y-%m-%d")
            lines.append(f"- [#{rec.id} | {date_tag}] {rec.content}")
        return "\n".join(lines)


def compute_temporal_decay(
    recorded_at: datetime,
    *,
    now: datetime,
    half_life_days: float,
    decay_floor: float,
) -> float:
    """Compute bounded exponential decay in [decay_floor, 1.0] based on memory age."""
    ref_now = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
    ref_rec = recorded_at if recorded_at.tzinfo is not None else recorded_at.replace(tzinfo=UTC)
    age_days = max(0.0, (ref_now - ref_rec).total_seconds() / 86400.0)
    exp_term = math.exp(-_LN2 * age_days / half_life_days)
    return decay_floor + (1.0 - decay_floor) * exp_term


def rank_hybrid_results(
    *,
    vector_hits: Sequence[tuple[MemoryRecord, float]],
    fts_hits: Sequence[tuple[MemoryRecord, float]],
    max_tokens: int = 600,
    top_k: int | None = None,
    config: RankingConfig | None = None,
    now: datetime | None = None,
    token_counter: TokenCounter = estimate_tokens,
) -> RetrievalResult:
    """Fuse vector KNN and FTS5 hits with RRF, apply temporal decay, and enforce token budget."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if top_k is not None and top_k <= 0:
        return RetrievalResult(items=(), total_candidates=0, total_tokens=0, truncated=False)

    cfg = config or RankingConfig()
    ref_now = now or datetime.now(UTC)

    records_by_id: dict[int, MemoryRecord] = {}
    rrf_scores: dict[int, float] = {}
    vec_distances: dict[int, float] = {}
    fts_scores: dict[int, float] = {}

    vec_rank = 0
    for record, distance in vector_hits:
        if cfg.max_vector_distance is not None and distance > cfg.max_vector_distance:
            continue
        vec_rank += 1
        records_by_id[record.id] = record
        vec_distances[record.id] = distance
        rrf_scores[record.id] = rrf_scores.get(record.id, 0.0) + (
            cfg.vector_weight / (cfg.rrf_k + vec_rank)
        )

    for fts_rank, (record, bm25_score) in enumerate(fts_hits, start=1):
        records_by_id[record.id] = record
        fts_scores[record.id] = bm25_score
        rrf_scores[record.id] = rrf_scores.get(record.id, 0.0) + (
            cfg.fts_weight / (cfg.rrf_k + fts_rank)
        )

    if not records_by_id:
        return RetrievalResult(items=(), total_candidates=0, total_tokens=0, truncated=False)

    scored: list[RankedMemory] = []
    for mem_id, record in records_by_id.items():
        base_rrf = rrf_scores[mem_id]
        decay = compute_temporal_decay(
            record.recorded_at,
            now=ref_now,
            half_life_days=cfg.half_life_days,
            decay_floor=cfg.decay_floor,
        )
        final_score = base_rrf * decay
        item_tokens = token_counter(record.content) + cfg.per_item_overhead_tokens
        scored.append(
            RankedMemory(
                record=record,
                relevance_score=final_score,
                rrf_score=base_rrf,
                decay_factor=decay,
                vector_distance=vec_distances.get(mem_id),
                fts_bm25=fts_scores.get(mem_id),
                estimated_tokens=item_tokens,
            )
        )

    scored.sort(
        key=lambda item: (
            -round(item.relevance_score, 12),
            -item.record.recorded_at.timestamp(),
            item.record.id,
        )
    )

    total_candidates = len(scored)
    truncated = False

    if top_k is not None and len(scored) > top_k:
        scored = scored[:top_k]
        truncated = True

    selected: list[RankedMemory] = []
    used_tokens = 0
    for candidate in scored:
        if used_tokens + candidate.estimated_tokens > max_tokens:
            truncated = True
            continue
        selected.append(candidate)
        used_tokens += candidate.estimated_tokens

    return RetrievalResult(
        items=tuple(selected),
        total_candidates=total_candidates,
        total_tokens=used_tokens,
        truncated=truncated,
    )
