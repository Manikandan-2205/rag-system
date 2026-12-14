"""Weaviate Cloud v4 async client wrapper."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import weaviate
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter, MetadataQuery

from app.models.schemas import ServiceStatus

logger = logging.getLogger(__name__)


class WeaviateRepository:
    """Async Weaviate Cloud vector store wrapper."""

    def __init__(self, url: str, api_key: str, collection_name: str) -> None:
        self._url = url.strip()
        self._api_key = api_key.strip()
        self._collection_name = collection_name.strip() or "KnowledgeChunk"
        self._client: weaviate.WeaviateAsyncClient | None = None

    def _is_configured(self) -> bool:
        return (
            bool(self._url)
            and bool(self._api_key)
            and "your-cluster-id" not in self._url
            and "your_weaviate" not in self._api_key
        )

    async def connect(self) -> None:
        """Connect to Weaviate Cloud if credentials are configured."""
        if not self._is_configured():
            logger.warning("Weaviate Cloud credentials are not configured; skipping connect.")
            return
        self._client = weaviate.use_async_with_weaviate_cloud(
            cluster_url=self._url,
            auth_credentials=Auth.api_key(self._api_key),
        )
        await self._client.connect()
        logger.info("Connected to Weaviate Cloud.")

    async def close(self) -> None:
        """Close the Weaviate async client."""
        if self._client is not None:
            await self._client.close()
            self._client = None
            logger.info("Closed Weaviate Cloud connection.")

    def _require_client(self) -> weaviate.WeaviateAsyncClient:
        if self._client is None:
            raise RuntimeError("Weaviate client is not connected or not configured.")
        return self._client

    async def check_health(self) -> ServiceStatus:
        """Verify Weaviate Cloud readiness."""
        if not self._is_configured():
            return ServiceStatus(ok=False, detail="WEAVIATE_URL / WEAVIATE_API_KEY not configured")
        if self._client is None:
            return ServiceStatus(ok=False, detail="Weaviate client not initialized")
        try:
            ready = await self._client.is_ready()
            return ServiceStatus(ok=bool(ready), detail="ready" if ready else "not ready")
        except Exception as exc:
            logger.exception("Weaviate health check failed")
            return ServiceStatus(ok=False, detail=str(exc))

    async def upsert_chunks(self, objects: list[dict[str, Any]]) -> None:
        """Insert chunk objects with precomputed symmetric vectors."""
        client = self._require_client()
        collection = client.collections.get(self._collection_name)
        for item in objects:
            await collection.data.insert(
                uuid=item["weaviate_uuid"],
                properties=item["properties"],
                vector=item["vector"],
            )

    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Remove all vector chunks belonging to a document."""
        if self._client is None:
            return
        collection = self._client.collections.get(self._collection_name)
        await collection.data.delete_many(
            where=Filter.by_property("document_id").equal(str(document_id))
        )

    async def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        alpha: float = 0.7,
        limit: int = 5,
        tenant_id: str = "default",
        document_ids: list[UUID] | None = None,
    ) -> list[dict[str, Any]]:
        """Run hybrid (vector + BM25) search with metadata filters."""
        client = self._require_client()
        collection = client.collections.get(self._collection_name)

        filters = Filter.all_of(
            [
                Filter.by_property("tenant_id").equal(tenant_id),
                Filter.by_property("status").equal("indexed"),
            ]
        )
        if document_ids:
            doc_filters = Filter.any_of(
                [Filter.by_property("document_id").equal(str(doc_id)) for doc_id in document_ids]
            )
            filters = Filter.all_of([filters, doc_filters])

        response = await collection.query.hybrid(
            query=query_text,
            vector=query_vector,
            alpha=alpha,
            limit=limit,
            filters=filters,
            return_metadata=MetadataQuery(score=True),
        )

        results: list[dict[str, Any]] = []
        for obj in response.objects:
            props = obj.properties or {}
            results.append(
                {
                    "weaviate_uuid": str(obj.uuid),
                    "document_id": str(props.get("document_id", "")),
                    "chunk_id": str(props.get("chunk_id", "")),
                    "chunk_index": int(props.get("chunk_index", 0)),
                    "title": str(props.get("title", "Untitled")),
                    "source_uri": props.get("source_uri"),
                    "content": str(props.get("content", "")),
                    "score": float(obj.metadata.score or 0.0),
                }
            )
        return results
