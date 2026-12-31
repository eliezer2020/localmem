from __future__ import annotations


class LocalMemError(Exception):
    """Base exception for all localmem failures."""


class EmbeddingDriftError(LocalMemError):
    """Raised when the configured embedding model or dimension mismatches stored metadata."""


class GuardrailViolationError(LocalMemError):
    """Raised when an LLM mutation proposal violates deterministic safety or scope invariants."""


class SemanticConflictError(LocalMemError):
    """Raised on OCC version mismatch when a candidate memory changed during inference."""


class StorageIntegrityError(LocalMemError):
    """Raised when an atomic persistence operation fails an expected row invariant."""


class ExtensionLoadError(LocalMemError):
    """Raised when SQLite cannot load the sqlite-vec extension in the current runtime."""


class StrictLocalViolationError(LocalMemError):
    """Raised when a remote endpoint is configured while strict_local=True."""


class ProviderError(LocalMemError):
    """Raised when the local LLM or embedding provider fails or returns invalid structured output."""
