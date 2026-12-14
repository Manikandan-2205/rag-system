"""Document ingestion pipeline: deduplication -> chunking -> embedding -> Neon & Weaviate."""

from __future__ import annotations

import hashlib
import logging
from uuid import UUID, uuid4

from app.core.config import Settings
from app.db.neon import NeonRepository
from app.db.weaviate_client import WeaviateRepository
from app.models.schemas import IngestDocumentRequest, IngestDocumentResponse
from app.services.cache import RagCacheManager
from app.services.chunker import chunk_text
from app.services.embeddings import EmbeddingClient

logger = logging.getLogger(__name__)


def compute_content_hash(content: str) -> str:
    """Compute deterministic SHA-256 hash of normalized document content."""
    return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()


class IngestionService:
    """Coordinates document deduplication, chunking, embedding, and dual writes."""

    def __init__(
        self,
        settings: Settings,
        neon_repo: NeonRepository,
        weaviate_repo: WeaviateRepository,
        embedding_client: EmbeddingClient,
        cache: RagCacheManager | None = None,
    ) -> None:
        self._settings = settings
        self._neon = neon_repo
        self._weaviate = weaviate_repo
        self._embeddings = embedding_client
        self._cache = cache

    async def ingest(
        self,
        request: IngestDocumentRequest,
        owner_id: UUID | None = None,
    ) -> IngestDocumentResponse:
        """Ingest a document idempotently into Neon and Weaviate."""
        content_hash = compute_content_hash(request.content)
        existing = await self._neon.get_document_by_hash(content_hash)
        if existing and existing.status == "indexed":
            return IngestDocumentResponse(document=existing, deduplicated=True)

        doc = await self._neon.create_document(
            title=request.title,
            source_uri=request.source_uri,
            content_hash=content_hash,
            embedding_model=self._embeddings.model,
            owner_id=owner_id,
            tenant_id=request.tenant_id,
        )

        try:
            chunks = chunk_text(
                request.content,
                chunk_size=self._settings.CHUNK_SIZE,
                chunk_overlap=self._settings.CHUNK_OVERLAP,
            )
            if not chunks:
                raise ValueError("Document produced zero non-empty chunks.")

            batch_size = 32
            vectors: list[list[float]] = []
            for start in range(0, len(chunks), batch_size):
                batch_texts = [c.text for c in chunks[start : start + batch_size]]
                vectors.extend(await self._embeddings.embed_texts(batch_texts))

            weaviate_objects = []
            neon_chunks = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                chunk_id = uuid4()
                weaviate_uuid = uuid4()
                weaviate_objects.append(
                    {
                        "weaviate_uuid": weaviate_uuid,
                        "vector": vector,
                        "properties": {
                            "document_id": str(doc.id),
                            "chunk_id": str(chunk_id),
                            "chunk_index": chunk.chunk_index,
                            "title": doc.title,
                            "source_uri": doc.source_uri or "",
                            "content": chunk.text,
                            "status": "indexed",
                            "tenant_id": request.tenant_id,
                            "embedding_model": self._embeddings.model,
                        },
                    }
                )
                neon_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "chunk_index": chunk.chunk_index,
                        "weaviate_uuid": weaviate_uuid,
                        "token_count": chunk.token_count,
                    }
                )

            await self._weaviate.upsert_chunks(weaviate_objects)
            indexed_doc = await self._neon.mark_document_indexed(doc.id, neon_chunks)
            if self._cache is not None:
                self._cache.invalidate_tenant(request.tenant_id)
            return IngestDocumentResponse(document=indexed_doc, deduplicated=False)
        except Exception as exc:
            logger.exception("Ingestion failed for document %s", doc.id)
            await self._neon.mark_document_failed(doc.id, str(exc))
            raise
