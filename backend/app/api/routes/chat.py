"""SSE streaming and LangGraph chat endpoints for grounded RAG responses."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.core.security import AuthenticatedPrincipal, get_current_user
from app.models.schemas import ChatRequest, GraphChatResponse

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_user),
) -> StreamingResponse:
    """Stream grounded RAG tokens and citations over Server-Sent Events."""
    scoped_payload = payload.model_copy(update={"tenant_id": principal.tenant_id})
    pipeline = request.app.state.rag_pipeline
    return StreamingResponse(
        pipeline.stream_answer(scoped_payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/graph", response_model=GraphChatResponse)
async def chat_graph(
    payload: ChatRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_user),
) -> GraphChatResponse:
    """Execute the LangGraph + LangChain RAG workflow with cache and checkpointer."""
    neon = request.app.state.neon
    session_id = await neon.ensure_chat_session(
        payload.session_id,
        title=payload.query,
        user_id=principal.user_id,
        tenant_id=principal.tenant_id,
    )
    await neon.save_chat_message(session_id, "user", payload.query)

    answer, citations, cache_hit = await request.app.state.rag_graph.run(
        query=payload.query,
        session_id=session_id,
        tenant_id=principal.tenant_id,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
    )
    await neon.save_chat_message(session_id, "assistant", answer, citations)
    return GraphChatResponse(
        session_id=session_id,
        answer=answer,
        citations=citations,
        cache_hit=cache_hit,
    )
