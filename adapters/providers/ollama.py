from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import TypeVar

import ollama
from pydantic import BaseModel, ValidationError

from localmem.domain.errors import ProviderError
from localmem.domain.models import ExtractedFact, MemoryDecision, MemoryRecord
from localmem.logging import configure_logging
from localmem.prompts.v1.extract import (
    EXTRACTION_SYSTEM_PROMPT,
    ExtractionBatch,
    build_extraction_user_prompt,
)
from localmem.prompts.v1.resolve import (
    RESOLUTION_SYSTEM_PROMPT,
    build_resolution_user_prompt,
)

logger = configure_logging()
TModel = TypeVar("TModel", bound=BaseModel)


def list_ollama_models(host: str = "http://127.0.0.1:11434", timeout: float = 10.0) -> list[str]:
    """Return installed model names from local Ollama daemon (used by `localmem doctor`)."""
    client = ollama.Client(host=host, timeout=timeout)
    response = client.list()
    models = getattr(response, "models", []) or []
    names: list[str] = []
    for item in models:
        name = getattr(item, "model", None) or getattr(item, "name", None)
        if isinstance(name, str):
            names.append(name)
    return names


class OllamaEmbedder:
    """Local Ollama embedding adapter enforcing truncate=False to avoid silent data loss."""

    def __init__(
        self,
        *,
        model: str = "granite-embedding:278m",
        dimensions: int = 768,
        host: str = "http://127.0.0.1:11434",
        keep_alive: str = "10m",
        timeout: float = 60.0,
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self._keep_alive = keep_alive
        self._client = ollama.Client(host=host, timeout=timeout)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._client.embed(
                model=self._model,
                input=list(texts),
                truncate=False,
                keep_alive=self._keep_alive,
            )
        except Exception as exc:
            raise ProviderError(f"Ollama embed failed for model '{self._model}': {exc}") from exc

        vectors = getattr(response, "embeddings", None)
        if not vectors or len(vectors) != len(texts):
            raise ProviderError(
                f"Ollama embed returned {len(vectors) if vectors else 0} vectors "
                f"for {len(texts)} inputs."
            )
        return [[float(x) for x in vec] for vec in vectors]


class OllamaExtractor:
    """Local Ollama SLM adapter using strict JSON schemas and bounded validation retries."""

    def __init__(
        self,
        *,
        model: str = "gemma4:12b",
        host: str = "http://127.0.0.1:11434",
        keep_alive: str = "10m",
        timeout: float = 60.0,
        max_json_retries: int = 1,
    ) -> None:
        self._model = model
        self._keep_alive = keep_alive
        self._max_json_retries = max_json_retries
        self._client = ollama.Client(host=host, timeout=timeout)

    @property
    def model_name(self) -> str:
        return self._model

    def _chat_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[TModel],
    ) -> TModel:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        json_schema = schema_cls.model_json_schema()
        last_error: Exception | None = None

        for attempt in range(self._max_json_retries + 1):
            try:
                response = self._client.chat(
                    model=self._model,
                    messages=messages,
                    format=json_schema,
                    options={"temperature": 0},
                    keep_alive=self._keep_alive,
                )
                raw_content = response.message.content or ""
                return schema_cls.model_validate_json(raw_content)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Structured output validation failed (%s) on attempt %d/%d: %s",
                    schema_cls.__name__,
                    attempt + 1,
                    self._max_json_retries + 1,
                    exc,
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON failed schema validation: {exc}. "
                            "Return ONLY valid JSON strictly conforming to the schema."
                        ),
                    }
                )
            except Exception as exc:
                raise ProviderError(
                    f"Ollama chat failed for model '{self._model}': {exc}"
                ) from exc

        raise ProviderError(
            f"Ollama returned invalid {schema_cls.__name__} JSON after retries: {last_error}"
        )

    def extract_facts(
        self,
        message: str,
        *,
        reference_time: datetime | None = None,
    ) -> list[ExtractedFact]:
        batch = self._chat_structured(
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            user_prompt=build_extraction_user_prompt(message, reference_time=reference_time),
            schema_cls=ExtractionBatch,
        )
        return batch.facts

    def propose_decision(
        self,
        *,
        fact: ExtractedFact,
        candidates: Sequence[MemoryRecord],
        slot_match: MemoryRecord | None = None,
    ) -> MemoryDecision:
        return self._chat_structured(
            system_prompt=RESOLUTION_SYSTEM_PROMPT,
            user_prompt=build_resolution_user_prompt(
                fact=fact,
                candidates=candidates,
                slot_match=slot_match,
            ),
            schema_cls=MemoryDecision,
        )
