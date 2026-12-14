"""Pydantic request, response, and citation schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ServiceStatus(BaseModel):
    """Health status for an individual backing service."""

    ok: bool
    detail: str = ""


class HealthResponse(BaseModel):
    """Overall API and dependency health."""

    status: Literal["healthy", "degraded"]
    neon: ServiceStatus
    weaviate: ServiceStatus


class IngestDocumentRequest(BaseModel):
    """Payload for ingesting a text/markdown document."""

    title: str = Field(..., min_length=1, max_length=300)
    content: str = Field(..., min_length=1)
    source_uri: str | None = Field(default=None, max_length=1000)
    tenant_id: str = Field(default="default", min_length=1, max_length=120)


class DocumentRecord(BaseModel):
    """Document metadata stored in Neon PostgreSQL."""

    id: UUID
    title: str
    source_uri: str | None = None
    status: str
    embedding_model: str
    chunk_count: int = 0
    error_message: str | None = None
    created_at: datetime


class IngestDocumentResponse(BaseModel):
    """Response returned after ingesting or deduplicating a document."""

    document: DocumentRecord
    deduplicated: bool = False


class Citation(BaseModel):
    """Grounded source chunk citation."""

    source_index: int
    document_id: str
    chunk_id: str
    chunk_index: int
    title: str
    source_uri: str | None = None
    excerpt: str
    score: float


class ChatRequest(BaseModel):
    """Chat query payload for RAG generation."""

    query: str = Field(..., min_length=1, max_length=4000)
    session_id: UUID | None = None
    tenant_id: str = Field(default="default", min_length=1, max_length=120)
    document_ids: list[UUID] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChatMessageRecord(BaseModel):
    """Persisted chat message record."""

    id: UUID
    session_id: UUID
    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = Field(default_factory=list)
    created_at: datetime


class RegisterRequest(BaseModel):
    """User registration payload."""

    email: str = Field(..., min_length=3, max_length=255)
    full_name: str = Field(..., min_length=1, max_length=200)
    password: str = Field(..., min_length=8, max_length=128)
    tenant_id: str = Field(default="default", min_length=1, max_length=120)


class LoginRequest(BaseModel):
    """User login payload."""

    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class UserPublic(BaseModel):
    """Public user profile returned by auth endpoints."""

    id: UUID | None = None
    email: str
    full_name: str
    role: str
    tenant_id: str


class AuthResponse(BaseModel):
    """Authentication response containing bearer token and user profile."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserPublic


class GraphChatResponse(BaseModel):
    """Response from the LangGraph RAG workflow endpoint."""

    session_id: UUID
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    cache_hit: bool = False
