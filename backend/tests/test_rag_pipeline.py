"""Unit tests for grounded RAG pipeline SSE streaming and citation building."""

from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest

from app.models.schemas import ChatRequest
from app.services.rag_pipeline import RagPipeline, build_citations, build_grounded_messages
from app.services.retriever import RetrievedChunk


class FakeNeonRepo:
    def __init__(self) -> None:
        self.saved_messages: list[tuple[UUID, str, str, list]] = []

    async def ensure_chat_session(self, session_id: UUID | None, title: str) -> UUID:
        return session_id or uuid4()

    async def save_chat_message(
        self,
        session_id: UUID,
        role: str,
        content: str,
        citations: list | None = None,
    ) -> UUID:
        self.saved_messages.append((session_id, role, content, citations or []))
        return uuid4()


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def retrieve(self, **kwargs) -> list[RetrievedChunk]:
        return self._chunks


class FakeLLM:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        for tok in self._tokens:
            yield tok


def test_build_citations_and_grounded_messages() -> None:
    chunks = [
        RetrievedChunk(
            document_id="doc-1",
            chunk_id="chunk-1",
            chunk_index=0,
            title="Architecture Doc",
            source_uri="https://example.com/arch",
            content="Weaviate hybrid search uses alpha=0.7.",
            score=0.91234,
        )
    ]
    citations = build_citations(chunks)
    assert len(citations) == 1
    assert citations[0].source_index == 1
    assert citations[0].score == 0.9123

    messages = build_grounded_messages("What alpha is used?", chunks)
    assert messages[0]["role"] == "system"
    assert "[Source 1]" in messages[1]["content"]


@pytest.mark.asyncio
async def test_rag_pipeline_streams_tokens_and_saves_citations() -> None:
    chunks = [
        RetrievedChunk(
            document_id="doc-1",
            chunk_id="chunk-1",
            chunk_index=0,
            title="RAG Guide",
            source_uri=None,
            content="Neon stores documents and chat_messages.",
            score=0.88,
        )
    ]
    neon = FakeNeonRepo()
    pipeline = RagPipeline(
        neon_repo=neon,  # type: ignore[arg-type]
        retriever=FakeRetriever(chunks),  # type: ignore[arg-type]
        llm_client=FakeLLM(["Neon ", "stores ", "documents [Source 1]."]),  # type: ignore[arg-type]
    )

    events = [
        frame
        async for frame in pipeline.stream_answer(ChatRequest(query="Where are docs stored?"))
    ]

    assert any(e.startswith("event: session") for e in events)
    assert any(e.startswith("event: citations") for e in events)
    assert sum(1 for e in events if e.startswith("event: token")) == 3
    assert any(e.startswith("event: done") for e in events)
    assert len(neon.saved_messages) == 2
    assert neon.saved_messages[1][1] == "assistant"
    assert neon.saved_messages[1][2] == "Neon stores documents [Source 1]."
    assert len(neon.saved_messages[1][3]) == 1


@pytest.mark.asyncio
async def test_rag_pipeline_refuses_when_no_chunks_found() -> None:
    neon = FakeNeonRepo()
    pipeline = RagPipeline(
        neon_repo=neon,  # type: ignore[arg-type]
        retriever=FakeRetriever([]),  # type: ignore[arg-type]
        llm_client=FakeLLM(["should not be called"]),  # type: ignore[arg-type]
    )

    events = [
        frame
        async for frame in pipeline.stream_answer(ChatRequest(query="Unknown topic?"))
    ]

    token_events = [e for e in events if e.startswith("event: token")]
    assert len(token_events) == 1
    assert "could not find relevant information" in token_events[0]
    assert any(e.startswith("event: done") for e in events)
