from __future__ import annotations

from collections.abc import Sequence

from localmem.domain.models import ExtractedFact, MemoryRecord

PROMPT_VERSION = "resolve-v1"

RESOLUTION_SYSTEM_PROMPT = """You are a semantic CRUD resolver for a local memory engine.
Given ONE newly extracted fact and a list of existing ACTIVE candidate memories, choose exactly ONE action:
- ADD: The new fact is genuinely new information that coexists with all existing memories.
  IMPORTANT: Learning a second language/tool (e.g., learning Python while using Java) or having a different scope (work vs home) or a future intention is ADD, NOT SUPERSEDE.
- SUPERSEDE: The new fact directly contradicts or updates an existing active memory (e.g., changed diet, moved to a new city, changed employer). You MUST specify `target_id` from the provided candidate IDs and provide the updated `content`.
- NOOP: The new fact is already captured equivalently by an existing active memory.

Strict constraints:
1. NEVER invent a `target_id` that is not present in the provided candidate list.
2. NEVER delete memories; only choose ADD, SUPERSEDE, or NOOP.
3. For ADD, `target_id` MUST be null and `content` MUST be non-empty.
4. For SUPERSEDE, `target_id` MUST be an integer from the candidates and `content` MUST be non-empty.
"""


def build_resolution_user_prompt(
    *,
    fact: ExtractedFact,
    candidates: Sequence[MemoryRecord],
    slot_match: MemoryRecord | None = None,
) -> str:
    lines: list[str] = []
    seen: set[int] = set()
    ordered: list[MemoryRecord] = []
    if slot_match is not None:
        ordered.append(slot_match)
        seen.add(slot_match.id)
    for cand in candidates:
        if cand.id not in seen:
            ordered.append(cand)
            seen.add(cand.id)

    for rec in ordered:
        slot_tag = f" | slot={rec.slot_key}" if rec.slot_key else ""
        lines.append(f"- [id={rec.id}{slot_tag}] {rec.content}")

    candidates_block = "\n".join(lines) if lines else "(none)"
    slot_hint = f" (slot_key={fact.slot_key})" if fact.slot_key else ""
    return (
        f"Existing ACTIVE memories:\n{candidates_block}\n\n"
        f"New fact{slot_hint}: {fact.content}\n"
        f"Evidence quote: {fact.evidence}\n\n"
        "Respond with strict JSON matching the MemoryDecision schema."
    )
