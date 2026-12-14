"""LangGraph + LangChain RAG orchestration with checkpointer and cache integration."""

from __future__ import annotations

import logging
from typing import Any, TypedDict
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.core.config import Settings
from app.models.schemas import Citation
from app.services.cache import RagCacheManager
from app.services.rag_pipeline import SYSTEM_PROMPT, build_citations, build_grounded_messages
from app.services.retriever import RetrievedChunk, RetrieverService

logger = logging.getLogger(__name__)


class RagGraphState(TypedDict):
    """State passed through LangGraph RAG nodes."""

    query: str
    session_id: str
    tenant_id: str
    document_ids: list[str]
    top_k: int
    chunks: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    answer: str
    cache_hit: bool


class LangGraphRagOrchestrator:
    """LangGraph workflow orchestrating cache lookup, hybrid retrieval, and LangChain generation."""

    def __init__(
        self,
        settings: Settings,
        retriever: RetrieverService,
        cache: RagCacheManager,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._cache = cache
        self._checkpointer = MemorySaver()
        self._graph = self._build_graph()

    def _build_llm(self, model_name: str) -> ChatOpenAI:
        return ChatOpenAI(
            model=model_name,
            api_key=self._settings.LLM_API_KEY,
            base_url=self._settings.LLM_BASE_URL.rstrip("/"),
            temperature=0.2,
            streaming=True,
        )

    def _build_graph(self):
        graph = StateGraph(RagGraphState)
        graph.add_node("check_cache", self._node_check_cache)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("generate", self._node_generate)

        graph.add_edge(START, "check_cache")
        graph.add_conditional_edges(
            "check_cache",
            lambda state: "hit" if state["cache_hit"] else "miss",
            {"hit": END, "miss": "retrieve"},
        )
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)

        return graph.compile(checkpointer=self._checkpointer)

    async def _node_check_cache(self, state: RagGraphState) -> dict[str, Any]:
        cached = self._cache.get_answer(
            tenant_id=state["tenant_id"],
            query=state["query"],
            document_ids=state.get("document_ids") or None,
            top_k=state["top_k"],
        )
        if cached is None:
            return {"cache_hit": False}
        return {
            "cache_hit": True,
            "answer": cached.answer,
            "citations": cached.citations,
        }

    async def _node_retrieve(self, state: RagGraphState) -> dict[str, Any]:
        doc_uuids = [UUID(d) for d in state.get("document_ids", [])] or None
        chunks = await self._retriever.retrieve(
            query=state["query"],
            tenant_id=state["tenant_id"],
            document_ids=doc_uuids,
            top_k=state["top_k"],
        )
        citations = [c.model_dump() for c in build_citations(chunks)]
        serialized_chunks = [
            {
                "document_id": c.document_id,
                "chunk_id": c.chunk_id,
                "chunk_index": c.chunk_index,
                "title": c.title,
                "source_uri": c.source_uri,
                "content": c.content,
                "score": c.score,
            }
            for c in chunks
        ]
        return {"chunks": serialized_chunks, "citations": citations}

    async def _node_generate(self, state: RagGraphState) -> dict[str, Any]:
        raw_chunks = state.get("chunks") or []
        if not raw_chunks:
            refusal = (
                "I could not find relevant information in the indexed knowledge base "
                "to answer your question."
            )
            return {"answer": refusal}

        chunks = [RetrievedChunk(**c) for c in raw_chunks]
        msg_dicts = build_grounded_messages(state["query"], chunks)
        lc_messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=msg_dicts[1]["content"]),
        ]

        models = [self._settings.LLM_MODEL]
        if (
            self._settings.LLM_FALLBACK_MODEL
            and self._settings.LLM_FALLBACK_MODEL != self._settings.LLM_MODEL
        ):
            models.append(self._settings.LLM_FALLBACK_MODEL)

        last_err: Exception | None = None
        for model_name in models:
            try:
                llm = self._build_llm(model_name)
                response = await llm.ainvoke(lc_messages)
                answer = str(response.content).strip()
                self._cache.set_answer(
                    tenant_id=state["tenant_id"],
                    query=state["query"],
                    document_ids=state.get("document_ids") or None,
                    top_k=state["top_k"],
                    answer=answer,
                    citations=state.get("citations") or [],
                )
                return {"answer": answer}
            except Exception as exc:
                last_err = exc
                logger.warning("LangChain model %s failed (%s)", model_name, exc)

        raise RuntimeError(f"All LangChain LLM models failed: {last_err}")

    async def run(
        self,
        query: str,
        session_id: UUID,
        tenant_id: str = "default",
        document_ids: list[UUID] | None = None,
        top_k: int | None = None,
    ) -> tuple[str, list[Citation], bool]:
        """Execute the compiled LangGraph RAG workflow for a session thread."""
        k = top_k or self._settings.TOP_K
        initial_state: RagGraphState = {
            "query": query,
            "session_id": str(session_id),
            "tenant_id": tenant_id,
            "document_ids": [str(d) for d in (document_ids or [])],
            "top_k": k,
            "chunks": [],
            "citations": [],
            "answer": "",
            "cache_hit": False,
        }
        result = await self._graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": str(session_id)}},
        )
        citations = [Citation(**c) for c in result.get("citations", [])]
        return result.get("answer", ""), citations, bool(result.get("cache_hit", False))
