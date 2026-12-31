from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from localmem.domain.errors import StrictLocalViolationError

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class LocalMemConfig(BaseSettings):
    """Runtime configuration for localmem with strict local-first defaults."""

    model_config = SettingsConfigDict(
        env_prefix="LOCALMEM_",
        env_file=".env",
        extra="ignore",
    )

    db_path: Path = Field(default_factory=lambda: Path.home() / ".localmem" / "memory.db")
    llm_model: str = "gemma4:12b"
    embed_model: str = "granite-embedding:278m"
    embed_dim: int = Field(default=768, gt=0)
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_keep_alive: str = "10m"
    ollama_timeout_seconds: float = Field(default=60.0, gt=0.0)
    strict_local: bool = True

    default_user_id: str = "default"
    default_agent_id: str = "default"
    busy_timeout_ms: int = Field(default=5000, gt=0)

    max_occ_retries: int = Field(default=3, ge=0, le=10)
    max_job_attempts: int = Field(default=3, ge=1, le=10)
    candidate_vector_k: int = Field(default=5, ge=1, le=50)
    candidate_fts_k: int = Field(default=3, ge=1, le=50)
    max_vector_distance: float = Field(default=0.75, gt=0.0, le=2.0)
    default_max_tokens: int = Field(default=600, gt=0)

    @model_validator(mode="after")
    def _enforce_strict_local(self) -> LocalMemConfig:
        if not self.strict_local:
            return self
        parsed = urlparse(self.ollama_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or host not in _LOOPBACK_HOSTS:
            raise StrictLocalViolationError(
                f"strict_local=True blocks non-local endpoint '{self.ollama_url}'. "
                f"Allowed hosts: {sorted(_LOOPBACK_HOSTS)}. "
                "Set strict_local=False explicitly to allow remote endpoints."
            )
        return self
