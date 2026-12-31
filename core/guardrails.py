from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from localmem.domain.errors import GuardrailViolationError
from localmem.domain.models import (
    DEFAULT_SLOT_REGISTRY,
    DecisionAction,
    ExtractedFact,
    FactDurability,
    MemoryDecision,
    MemoryRecord,
    MemoryStatus,
    SlotCardinality,
    SlotRegistry,
    ValidatedDecision,
    compute_content_hash,
    normalize_text,
)

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


@dataclass(frozen=True)
class GuardrailPolicy:
    max_fact_chars: int = 500
    require_grounded_evidence: bool = True
    min_evidence_token_overlap: float = 0.85


def _fold_text(text: str) -> str:
    """Lowercase and remove diacritics so 'México' matches 'Mexico' deterministically."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(_TOKEN_RE.findall(stripped.lower()))


def is_evidence_grounded(
    evidence: str,
    source_message: str,
    *,
    min_overlap: float = 0.85,
) -> bool:
    """Verify deterministically that the SLM's cited evidence exists in the original message."""
    folded_ev = _fold_text(evidence)
    folded_src = _fold_text(source_message)
    if not folded_ev or not folded_src:
        return False
    if folded_ev in folded_src:
        return True

    ev_tokens = folded_ev.split()
    src_tokens = set(folded_src.split())
    if len(ev_tokens) < 2:
        return False
    matched = sum(1 for tok in ev_tokens if tok in src_tokens)
    return (matched / len(ev_tokens)) >= min_overlap


def _assert_in_scope(record: MemoryRecord, user_id: str, agent_id: str) -> None:
    if record.user_id != user_id or record.agent_id != agent_id:
        raise GuardrailViolationError(
            f"Scope violation: candidate memory {record.id} does not belong to "
            f"user_id='{user_id}', agent_id='{agent_id}'."
        )
    if record.status != MemoryStatus.ACTIVE:
        raise GuardrailViolationError(
            f"State violation: candidate memory {record.id} is '{record.status}', not 'active'."
        )


def _format_reason(base: str, notes: Sequence[str]) -> str:
    if not notes:
        return base
    suffix = " | ".join(notes)
    return f"{base} [{suffix}]" if base else f"[{suffix}]"


def validate_decision(
    *,
    user_id: str,
    agent_id: str,
    source_message: str,
    fact: ExtractedFact,
    decision: MemoryDecision,
    candidates: Sequence[MemoryRecord],
    slot_match: MemoryRecord | None = None,
    slot_registry: SlotRegistry = DEFAULT_SLOT_REGISTRY,
    policy: GuardrailPolicy | None = None,
) -> ValidatedDecision:
    """Validate and normalize an SLM CRUD proposal into an OCC-safe, invariant-checked decision."""
    cfg = policy or GuardrailPolicy()
    notes: list[str] = []

    if fact.durability == FactDurability.EPHEMERAL:
        notes.append("guardrail:ephemeral_fact_skipped")
        return ValidatedDecision(
            action=DecisionAction.NOOP,
            reason=_format_reason(decision.reason, notes),
            category=fact.category,
            confidence=fact.confidence,
            guardrail_notes=tuple(notes),
        )

    if cfg.require_grounded_evidence and not is_evidence_grounded(
        fact.evidence,
        source_message,
        min_overlap=cfg.min_evidence_token_overlap,
    ):
        raise GuardrailViolationError(
            f"Ungrounded fact: evidence '{fact.evidence}' is not supported by source_message."
        )

    candidate_map: dict[int, MemoryRecord] = {}
    for cand in candidates:
        _assert_in_scope(cand, user_id, agent_id)
        candidate_map[cand.id] = cand

    if slot_match is not None:
        _assert_in_scope(slot_match, user_id, agent_id)
        candidate_map[slot_match.id] = slot_match

    allowed_ids = set(candidate_map.keys())
    action = decision.action
    target_id = decision.target_id
    content = normalize_text(decision.content) if decision.content else None

    if content is not None and len(content) > cfg.max_fact_chars:
        raise GuardrailViolationError(
            f"Proposed fact exceeds max_fact_chars ({len(content)} > {cfg.max_fact_chars})."
        )

    if action == DecisionAction.SUPERSEDE:
        if target_id is None or target_id not in allowed_ids:
            raise GuardrailViolationError(
                f"Hallucinated or out-of-scope target_id={target_id} for SUPERSEDE. "
                f"Allowed active IDs: {sorted(allowed_ids)}."
            )
    elif action == DecisionAction.NOOP and target_id is not None and target_id not in allowed_ids:
        notes.append(f"guardrail:cleared_invalid_noop_target({target_id})")
        target_id = None

    slot_def = slot_registry.resolve(fact.slot_key)
    if slot_def is not None:
        effective_slot_key: str | None = slot_def.key
        is_single_slot = slot_def.cardinality == SlotCardinality.SINGLE
        if fact.slot_key != slot_def.key:
            notes.append(f"guardrail:slot_normalized({fact.slot_key}->{slot_def.key})")
    else:
        if fact.slot_key is not None:
            notes.append(f"guardrail:unknown_slot_dropped({fact.slot_key})")
        effective_slot_key = None
        is_single_slot = False

    if action == DecisionAction.SUPERSEDE and target_id is not None:
        target_record = candidate_map[target_id]
        if effective_slot_key is None and target_record.slot_key is not None:
            effective_slot_key = target_record.slot_key
            is_single_slot = target_record.is_single_slot
            notes.append(f"guardrail:inherited_slot_key({effective_slot_key})")

    if action in (DecisionAction.ADD, DecisionAction.SUPERSEDE) and content:
        proposed_hash = compute_content_hash(content)
        for existing in candidate_map.values():
            if existing.content_hash == proposed_hash:
                notes.append(f"guardrail:exact_duplicate_hash(id={existing.id})")
                return ValidatedDecision(
                    action=DecisionAction.NOOP,
                    target_id=existing.id,
                    expected_version=existing.version,
                    reason=_format_reason(decision.reason, notes),
                    slot_key=effective_slot_key,
                    is_single_slot=is_single_slot,
                    category=fact.category,
                    valid_from=fact.valid_from,
                    confidence=fact.confidence,
                    guardrail_notes=tuple(notes),
                )

    if slot_match is not None and is_single_slot and effective_slot_key is not None:
        if action == DecisionAction.ADD:
            action = DecisionAction.SUPERSEDE
            target_id = slot_match.id
            notes.append(f"guardrail:single_slot_promoted_to_supersede(id={slot_match.id})")
        elif action == DecisionAction.SUPERSEDE and target_id != slot_match.id:
            raise GuardrailViolationError(
                f"Single-slot conflict: slot_key='{effective_slot_key}' is owned by "
                f"memory_id={slot_match.id}, cannot SUPERSEDE memory_id={target_id}."
            )

    expected_version: int | None = None
    if target_id is not None:
        expected_version = candidate_map[target_id].version

    return ValidatedDecision(
        action=action,
        target_id=target_id,
        expected_version=expected_version,
        content=content,
        evidence=fact.evidence,
        reason=_format_reason(decision.reason, notes),
        slot_key=effective_slot_key,
        is_single_slot=is_single_slot,
        category=fact.category,
        valid_from=fact.valid_from,
        confidence=fact.confidence,
        guardrail_notes=tuple(notes),
    )
