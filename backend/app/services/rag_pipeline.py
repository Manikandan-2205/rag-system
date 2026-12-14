"""End-to-end RAG pipeline: retrieve -> ground -> stream SSE response."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from app.db.neon import NeonRepository
from app.models.schemas import ChatRequest, Citation
from app.services.llm import LLMClient
from app.services.retriever import RetrievedChunk, RetrieverService

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a grounded assistant answering questions strictly from the provided sources.
Rules:
1. Cite supporting sources inline using [Source 1], [Source 2], etc.
2. Only state facts directly supported by the provided sources.
3. If the sources do not contain enough information to answer, clearly state that the answer is not in the provided knowledge base."""


def format_sse(event: str, data: object) -> str:
    """Format a Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """Convert retrieved chunks into numbered Citation objects."""
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        excerpt = chunk.content.strip()
        if len(excerpt) > 280:
            excerpt = excerpt[:277].rstrip() + "..."
        citations.append(
            Citation(
                source_index=idx,
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                title=chunk.title,
                source_uri=chunk.source_uri,
                excerpt=excerpt,
                score=round(chunk.score, 4),
            )
        )
    return citations


def build_grounded_messages(query: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    """Build chat messages with numbered [Source N] context blocks."""
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"[Source {idx}] Title: {chunk.title} (chunk {chunk.chunk_index})"
        if chunk.source_uri:
            header += f" | URI: {chunk.source_uri}"
        context_blocks.append(f"{header}\n{chunk.content}")

    context_text = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context above and cite sources inline as [Source N]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


class RagPipeline:
    """Coordinates retrieval, grounding, streaming generation, and chat persistence."""

    def __init__(
        self,
        neon_repo: NeonRepository,
        retriever: RetrieverService,
        llm_client: LLMClient,
    ) -> None:
        self._neon = neon_repo
        self._retriever = retriever
        self._llm = llm_client

    async def stream_answer(self, request: ChatRequest) -> AsyncIterator[str]:
        """Yield SSE frames for session, citations, streamed tokens, and completion."""
        session_id = await self._neon.ensure_chat_session(
            request.session_id,
            title=request.query,
        )
        await self._neon.save_chat_message(session_id, "user", request.query)
        yield format_sse("session", {"session_id": str(session_id)})

        try:
            chunks = await self._retriever.retrieve(
                query=request.query,
                tenant_id=request.tenant_id,
                document_ids=request.document_ids,
                top_k=request.top_k,
            )
            citations = build_citations(chunks)
            yield format_sse("citations", [c.model_dump() for c in citations])

            if not chunks:
                refusal = (
                    "I could not find relevant information in the indexed knowledge base "
                    "to answer your question."
                )
                yield format_sse("token", {"token": refusal})
                await self._neon.save_chat_message(session_id, "assistant", refusal, [])
                yield format_sse("done", {"session_id": str(session_id)})
                return

            messages = build_grounded_messages(request.query, chunks)
            full_answer_parts: list[str] = []
            async for token in self._llm.stream_chat(messages):
                full_answer_parts.append(token)
                yield format_sse("token", {"token": token})

            full_answer = "".join(full_answer_parts).strip()
            await self._neon.save_chat_message(
                session_id,
                "assistant",
                full_answer,
                citations,
            )
            yield format_sse("done", {"session_id": str(session_id)})
        except Exception as exc:
            logger.exception("RAG pipeline error")
            yield format_sse("error", {"message": str(exc)})
