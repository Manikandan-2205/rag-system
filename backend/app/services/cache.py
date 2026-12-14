"""TTL/LRU cache management for embeddings, retrieval results, and grounded answers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from cachetools import TTLCache


def _hash_key(*parts: str) -> str:
    joined = "|".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedAnswer:
    """Cached grounded answer and its citations."""

    answer: str
    citations: list[dict[str, Any]]


class RagCacheManager:
    """In-memory TTL cache manager with tenant-scoped invalidation."""

    def __init__(
        self,
        embedding_maxsize: int = 2048,
        embedding_ttl: int = 3600,
        answer_maxsize: int = 512,
        answer_ttl: int = 600,
    ) -> None:
        self._embedding_cache: TTLCache[str, list[float]] = TTLCache(
            maxsize=embedding_maxsize, ttl=embedding_ttl
        )
        self._answer_cache: TTLCache[str, CachedAnswer] = TTLCache(
            maxsize=answer_maxsize, ttl=answer_ttl
        )
        self._tenant_versions: dict[str, int] = {}

    def _tenant_version(self, tenant_id: str) -> int:
        return self._tenant_versions.get(tenant_id, 0)

    def invalidate_tenant(self, tenant_id: str) -> None:
        """Bump tenant cache version when documents are ingested or deleted."""
        self._tenant_versions[tenant_id] = self._tenant_version(tenant_id) + 1

    def get_embedding(self, model: str, text: str) -> list[float] | None:
        key = _hash_key("emb", model, text.strip())
        return self._embedding_cache.get(key)

    def set_embedding(self, model: str, text: str, vector: list[float]) -> None:
        key = _hash_key("emb", model, text.strip())
        self._embedding_cache[key] = vector

    def get_answer(
        self,
        tenant_id: str,
        query: str,
        document_ids: list[str] | None,
        top_k: int,
    ) -> CachedAnswer | None:
        version = str(self._tenant_version(tenant_id))
        doc_key = ",".join(sorted(document_ids or []))
        key = _hash_key("ans", tenant_id, version, doc_key, str(top_k), query.strip())
        return self._answer_cache.get(key)

    def set_answer(
        self,
        tenant_id: str,
        query: str,
        document_ids: list[str] | None,
        top_k: int,
        answer: str,
        citations: list[dict[str, Any]],
    ) -> None:
        version = str(self._tenant_version(tenant_id))
        doc_key = ",".join(sorted(document_ids or []))
        key = _hash_key("ans", tenant_id, version, doc_key, str(top_k), query.strip())
        self._answer_cache[key] = CachedAnswer(answer=answer, citations=citations)

    def stats(self) -> dict[str, int]:
        """Return current cache item counts."""
        return {
            "embedding_entries": len(self._embedding_cache),
            "answer_entries": len(self._answer_cache),
        }
