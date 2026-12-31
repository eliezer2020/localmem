from __future__ import annotations

import re
from dataclasses import dataclass

from localmem.domain.models import compute_content_hash, normalize_text

_TRIVIAL_MESSAGES = frozenset(
    {
        "ok",
        "okay",
        "k",
        "si",
        "sí",
        "no",
        "yes",
        "yep",
        "nope",
        "thanks",
        "thank you",
        "thx",
        "gracias",
        "muchas gracias",
        "hola",
        "hello",
        "hi",
        "hey",
        "buenos dias",
        "buenos días",
        "buenas tardes",
        "buenas noches",
        "good morning",
        "good night",
        "listo",
        "entendido",
        "perfecto",
        "genial",
        "cool",
        "nice",
        "got it",
        "sure",
        "bye",
        "adios",
        "adiós",
    }
)

_PUNCT_STRIP_RE = re.compile(r"^[\s¡!¿?.,;:\-]+|[\s¡!¿?.,;:\-]+$")


@dataclass(frozen=True)
class GatekeeperDecision:
    should_process: bool
    reason: str
    normalized_message: str
    message_hash: str


def evaluate_message(message: str, *, min_chars: int = 6) -> GatekeeperDecision:
    """Cheap deterministic pre-filter to avoid wasting local SLM inference on noise."""
    normalized = normalize_text(message)
    msg_hash = compute_content_hash(normalized) if normalized else ""

    if not normalized:
        return GatekeeperDecision(False, "empty_message", "", msg_hash)

    cleaned_lower = _PUNCT_STRIP_RE.sub("", normalized.lower())
    if cleaned_lower in _TRIVIAL_MESSAGES:
        return GatekeeperDecision(False, "trivial_acknowledgement", normalized, msg_hash)

    if len(cleaned_lower) < min_chars:
        return GatekeeperDecision(False, "too_short", normalized, msg_hash)

    # Pure standalone questions without declarative clauses rarely contain user facts
    if normalized.endswith("?") and "." not in normalized and "," not in normalized:
        words = cleaned_lower.split()
        if len(words) <= 8:
            return GatekeeperDecision(False, "short_question", normalized, msg_hash)

    return GatekeeperDecision(True, "passed", normalized, msg_hash)
