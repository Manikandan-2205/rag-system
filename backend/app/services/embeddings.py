"""Symmetric embedding client for document ingestion and query embedding."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from app.services.cache import RagCacheManager


def l2_normalize(vector: list[float]) -> list[float]:
    """Return unit-length L2-normalized vector for symmetric cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class EmbeddingClient:
    """Async OpenAI-compatible embedding client."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int | None = None,
        timeout: float = 30.0,
        cache: RagCacheManager | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._dimensions = dimensions
        self._timeout = timeout
        self._cache = cache

    @property
    def model(self) -> str:
        """Return configured embedding model identifier."""
        return self._model

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed one or more texts using the exact same model and normalization."""
        if not texts:
            return []
        if not self._api_key or "your_openrouter" in self._api_key:
            raise RuntimeError("EMBEDDING_API_KEY is not configured.")

        payload: dict[str, object] = {
            "model": self._model,
            "input": texts,
        }
        if self._dimensions and self._dimensions > 0:
            payload["dimensions"] = self._dimensions

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/embeddings",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        items = sorted(data["data"], key=lambda item: item["index"])
        return [l2_normalize(item["embedding"]) for item in items]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single user query symmetrically with TTL caching."""
        if self._cache is not None:
            cached = self._cache.get_embedding(self._model, query)
            if cached is not None:
                return cached
        vectors = await self.embed_texts([query])
        if self._cache is not None:
            self._cache.set_embedding(self._model, query, vectors[0])
        return vectors[0]
