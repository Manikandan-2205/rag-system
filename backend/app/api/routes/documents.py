"""Document ingestion, listing, and deletion endpoints with tenant authorization."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.core.security import AuthenticatedPrincipal, get_current_user
from app.models.schemas import (
    DocumentRecord,
    IngestDocumentRequest,
    IngestDocumentResponse,
)

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post(
    "/ingest",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(
    payload: IngestDocumentRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_user),
) -> IngestDocumentResponse:
    """Ingest a document into Neon PostgreSQL and Weaviate Cloud."""
    scoped_payload = payload.model_copy(update={"tenant_id": principal.tenant_id})
    try:
        return await request.app.state.ingestion.ingest(
            scoped_payload,
            owner_id=principal.user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("", response_model=list[DocumentRecord])
async def list_documents(
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_user),
) -> list[DocumentRecord]:
    """List all documents belonging to the caller's tenant."""
    return await request.app.state.neon.list_documents(tenant_id=principal.tenant_id)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: UUID,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_user),
) -> None:
    """Delete a document from Weaviate Cloud and Neon PostgreSQL."""
    deleted = await request.app.state.neon.delete_document(
        document_id,
        tenant_id=principal.tenant_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    await request.app.state.weaviate.delete_by_document_id(document_id)
    request.app.state.cache.invalidate_tenant(principal.tenant_id)
