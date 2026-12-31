from __future__ import annotations

import hashlib
import re
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_WHITESPACE_RE = re.compile(r"\s+")
_SLOT_KEY_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")


def normalize_text(text: str) -> str:
    """Collapse whitespace and strip edges without altering semantic casing."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash on normalized lowercase text."""
    canonical = normalize_text(text).lower()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DELETED = "deleted"


class MemoryCategory(StrEnum):
    PREFERENCE = "preference"
    PROFILE = "profile"
    CONSTRAINT = "constraint"
    PROJECT = "project"
    GENERAL = "general"


class FactDurability(StrEnum):
    DURABLE = "durable"
    EPHEMERAL = "ephemeral"


class DecisionAction(StrEnum):
    """Actions allowed for SLM-driven semantic CRUD in v0.1."""

    ADD = "ADD"
    SUPERSEDE = "SUPERSEDE"
    NOOP = "NOOP"


class AuditAction(StrEnum):
    """Full audit vocabulary including explicit deterministic FORGET."""

    ADD = "ADD"
    SUPERSEDE = "SUPERSEDE"
    NOOP = "NOOP"
    FORGET = "FORGET"


class SlotCardinality(StrEnum):
    SINGLE = "single"
    SET = "set"


class JobStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    DEAD_LETTER = "dead_letter"


class SlotDefinition(BaseModel):
    """Canonical slot metadata controlling uniqueness invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    cardinality: SlotCardinality
    aliases: tuple[str, ...] = ()


class SlotRegistry:
    """Extensible registry mapping raw SLM slot proposals to canonical definitions."""

    def __init__(self, definitions: tuple[SlotDefinition, ...]) -> None:
        self._canonical: dict[str, SlotDefinition] = {}
        self._alias_map: dict[str, str] = {}
        for definition in definitions:
            self._canonical[definition.key] = definition
            self._alias_map[definition.key] = definition.key
            for alias in definition.aliases:
                self._alias_map[alias] = definition.key

    @property
    def canonical_keys(self) -> tuple[str, ...]:
        return tuple(self._canonical.keys())

    def resolve(self, raw_key: str | None) -> SlotDefinition | None:
        if raw_key is None:
            return None
        cleaned = raw_key.strip().lower().replace(" ", "_")
        canonical = self._alias_map.get(cleaned)
        if canonical is None:
            return None
        return self._canonical[canonical]


DEFAULT_SLOT_REGISTRY = SlotRegistry(
    definitions=(
        SlotDefinition(
            key="user.city",
            cardinality=SlotCardinality.SINGLE,
            aliases=("user.location", "user.residence", "profile.city"),
        ),
        SlotDefinition(
            key="user.diet",
            cardinality=SlotCardinality.SINGLE,
            aliases=("user.dietary_preference", "profile.diet"),
        ),
        SlotDefinition(
            key="user.primary_language",
            cardinality=SlotCardinality.SINGLE,
            aliases=("user.language",),
        ),
        SlotDefinition(
            key="user.employer",
            cardinality=SlotCardinality.SINGLE,
            aliases=("user.company", "user.job_company"),
        ),
        SlotDefinition(
            key="user.role",
            cardinality=SlotCardinality.SINGLE,
            aliases=("user.job_title", "user.occupation"),
        ),
        SlotDefinition(
            key="user.skills",
            cardinality=SlotCardinality.SET,
            aliases=("user.programming_languages", "user.tech_stack"),
        ),
        SlotDefinition(
            key="user.favorite_foods",
            cardinality=SlotCardinality.SET,
            aliases=("user.food_preferences",),
        ),
        SlotDefinition(
            key="project.stack",
            cardinality=SlotCardinality.SET,
            aliases=("project.dependencies",),
        ),
    )
)


class ExtractedFact(BaseModel):
    """Atomic proposition emitted by the SLM extraction stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = Field(..., min_length=1, max_length=1000)
    evidence: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Short verbatim quote from the source message supporting this fact.",
    )
    category: MemoryCategory = MemoryCategory.GENERAL
    durability: FactDurability = FactDurability.DURABLE
    slot_key: str | None = Field(
        default=None,
        description="Optional canonical slot key like 'user.city' or 'user.diet'.",
    )
    valid_from: datetime | None = Field(
        default=None,
        description="Only set when the source message explicitly specifies when the fact began.",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("content", "evidence")
    @classmethod
    def _clean_required_text(cls, value: str) -> str:
        cleaned = normalize_text(value)
        if not cleaned:
            raise ValueError("field must not be empty")
        return cleaned

    @field_validator("slot_key")
    @classmethod
    def _normalize_slot_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower().replace(" ", "_")
        if not cleaned:
            return None
        if not _SLOT_KEY_RE.match(cleaned):
            return None
        return cleaned


class MemoryDecision(BaseModel):
    """Raw CRUD mutation proposed by the SLM before deterministic guardrail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: DecisionAction
    target_id: int | None = None
    content: str | None = None
    reason: str = Field(default="", max_length=500)

    @field_validator("content")
    @classmethod
    def _clean_content(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = normalize_text(value)
        return cleaned or None

    @model_validator(mode="after")
    def _check_action_contract(self) -> MemoryDecision:
        if self.action == DecisionAction.ADD:
            if self.target_id is not None:
                raise ValueError("ADD decision must not specify target_id")
            if not self.content:
                raise ValueError("ADD decision requires non-empty content")
        elif self.action == DecisionAction.SUPERSEDE:
            if self.target_id is None:
                raise ValueError("SUPERSEDE decision requires target_id")
            if not self.content:
                raise ValueError("SUPERSEDE decision requires non-empty content")
        return self


class ValidatedDecision(BaseModel):
    """Mutation approved by guardrails, enriched with OCC expected_version and slot invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: DecisionAction
    target_id: int | None = None
    expected_version: int | None = None
    content: str | None = None
    evidence: str = ""
    reason: str = ""
    slot_key: str | None = None
    is_single_slot: bool = False
    category: MemoryCategory = MemoryCategory.GENERAL
    valid_from: datetime | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    guardrail_notes: tuple[str, ...] = ()


class MemoryRecord(BaseModel):
    """Persisted memory row mapped from SQLite."""

    model_config = ConfigDict(frozen=True)

    id: int
    user_id: str
    agent_id: str
    content: str
    content_hash: str
    evidence: str
    category: MemoryCategory
    slot_key: str | None
    is_single_slot: bool
    status: MemoryStatus
    version: int
    superseded_by: int | None
    confidence: float
    recorded_at: datetime
    updated_at: datetime
    valid_from: datetime | None
    valid_to: datetime | None


class AuditEvent(BaseModel):
    """Audit log entry tracking mutations and privacy deletions."""

    model_config = ConfigDict(frozen=True)

    id: int
    memory_id: int
    previous_memory_id: int | None
    user_id: str
    action: AuditAction
    old_content: str | None
    new_content: str | None
    reason: str | None
    source_message_hash: str | None
    model_used: str
    created_at: datetime


class IngestionJob(BaseModel):
    """Persistent local ingestion queue record."""

    model_config = ConfigDict(frozen=True)

    id: int
    user_id: str
    agent_id: str
    idempotency_key: str | None
    raw_message: str
    status: JobStatus
    attempts: int
    last_error: str | None
    created_at: datetime
    updated_at: datetime


class StorageStats(BaseModel):
    """Operational summary for doctor, CLI stats, and MCP memory_status."""

    model_config = ConfigDict(frozen=True)

    active_memories: int
    superseded_memories: int
    deleted_memories: int
    pending_jobs: int
    processing_jobs: int
    dead_letter_jobs: int
    embed_model: str
    embed_dim: int
    schema_version: str
