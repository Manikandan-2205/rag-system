"""Hybrid retrieval and optional reranking over Weaviate Cloud."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import UUID

import httpx

from app.core.config import Settings
from app.db.weaviate_client import WeaviateRepository
from app.services.embeddings import EmbeddingClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """Retrieved chunk ready for grounding and citation."""

    document_id: str
    chunk_id: str
    chunk_index: int
    title: str
    source_uri: str | None
    content: str
    score: float


class RetrieverService:
    """Symmetric hybrid search + optional reranking."""

    def __init__(
        self,
        settings: Settings,
        embedding_client: EmbeddingClient,
        weaviate_repo: WeaviateRepository,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_client
        self._weaviate = weaviate_repo

    async def retrieve(
        self,
        query: str,
        tenant_id: str = "default",
        document_ids: list[UUID] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Embed query symmetrically, run hybrid search, and optionally rerank."""
        k = top_k or self._settings.TOP_K
        candidate_limit = (
            max(k, self._settings.RERANK_CANDIDATES)
            if self._settings.RERANK_ENABLED
            else k
        )

        query_vector = await self._embeddings.embed_query(query)
        hits = await self._weaviate.hybrid_search(
            query_text=query,
            query_vector=query_vector,
            alpha=self._settings.HYBRID_ALPHA,
            limit=candidate_limit,
            tenant_id=tenant_id,
            document_ids=document_ids,
        )

        chunks = [
            RetrievedChunk(
                document_id=hit["document_id"],
                chunk_id=hit["chunk_id"],
                chunk_index=hit["chunk_index"],
                title=hit["title"],
                source_uri=hit["source_uri"],
                content=hit["content"],
                score=hit["score"],
            )
            for hit in hits
        ]

        if self._settings.RERANK_ENABLED and len(chunks) > k:
            chunks = await self._rerank(query, chunks, k)

        return chunks[:k]

    async def _rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Optionally rerank candidate chunks via an OpenAI-compatible rerank endpoint."""
        api_key = self._settings.EMBEDDING_API_KEY.strip()
        base_url = self._settings.EMBEDDING_BASE_URL.rstrip("/")
        if not api_key:
            return chunks[:top_k]

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.post(
                    f"{base_url}/rerank",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._settings.RERANK_MODEL,
                        "query": query,
                        "documents": [c.content for c in chunks],
                        "top_n": top_k,
                    },
                )
                response.raise_for_status()
                results = response.json().get("results", [])

            reranked: list[RetrievedChunk] = []
            for item in results:
                idx = int(item["index"])
                chunk = chunks[idx]
                reranked.append(
                    RetrievedChunk(
                        document_id=chunk.document_id,
                        chunk_id=chunk.chunk_id,
                        chunk_index=chunk.chunk_index,
                        title=chunk.title,
                        source_uri=chunk.source_uri,
                        content=chunk.content,
                        score=float(item.get("relevance_score", chunk.score)),
                    )
                )
            return reranked or chunks[:top_k]
        except Exception as exc:
            logger.warning("Reranker failed (%s); falling back to hybrid order.", exc)
            return chunks[:top_k]
