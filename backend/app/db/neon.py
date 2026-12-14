"""Neon PostgreSQL repository backed by SQLAlchemy 2.0 async ORM."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.database import DatabaseManager
from app.db.models import (
    AuthSession,
    ChatMessage,
    ChatSession,
    Document,
    DocumentChunk,
    User,
)
from app.models.schemas import Citation, DocumentRecord, ServiceStatus

logger = logging.getLogger(__name__)


class NeonRepository:
    """Async PostgreSQL repository using SQLAlchemy 2.0 ORM."""

    def __init__(self, database_url: str) -> None:
        self._db = DatabaseManager(database_url)

    async def connect(self, auto_create_tables: bool = True) -> None:
        """Open SQLAlchemy async engine and create missing tables."""
        await self._db.connect(auto_create_tables=auto_create_tables)

    async def close(self) -> None:
        """Dispose SQLAlchemy async engine."""
        await self._db.close()

    def _session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._db.session_factory is None:
            raise RuntimeError("Neon SQLAlchemy session factory is not initialized.")
        return self._db.session_factory

    async def check_health(self) -> ServiceStatus:
        """Verify Neon PostgreSQL connectivity."""
        if self._db.session_factory is None:
            return ServiceStatus(ok=False, detail="NEON_DATABASE_URL not configured")
        try:
            async with self._db.session_factory() as session:
                await session.execute(text("SELECT 1"))
            return ServiceStatus(ok=True, detail="connected")
        except Exception as exc:
            logger.exception("Neon health check failed")
            return ServiceStatus(ok=False, detail=str(exc))

    # --- Users & Auth Sessions ---

    async def get_user_by_email(self, email: str) -> User | None:
        factory = self._session_factory()
        async with factory() as session:
            result = await session.execute(select(User).where(User.email == email.lower()))
            return result.scalar_one_or_none()

    async def get_user_by_id(self, user_id: UUID) -> User | None:
        factory = self._session_factory()
        async with factory() as session:
            result = await session.execute(select(User).where(User.id == user_id))
            return result.scalar_one_or_none()

    async def create_user(
        self,
        email: str,
        full_name: str,
        password_hash: str,
        role: str = "user",
        tenant_id: str = "default",
    ) -> User:
        factory = self._session_factory()
        async with factory() as session:
            user = User(
                email=email.lower(),
                full_name=full_name,
                password_hash=password_hash,
                role=role,
                tenant_id=tenant_id,
            )
            session.add(user)
            await session.commit()
            await session.refresh(user)
            return user

    async def create_auth_session(
        self,
        user_id: UUID,
        token_hash: str,
        expires_at: datetime,
        user_agent: str | None = None,
    ) -> AuthSession:
        factory = self._session_factory()
        async with factory() as session:
            auth_session = AuthSession(
                user_id=user_id,
                token_hash=token_hash,
                expires_at=expires_at,
                user_agent=user_agent,
            )
            session.add(auth_session)
            await session.commit()
            await session.refresh(auth_session)
            return auth_session

    async def get_valid_auth_session(self, token_hash: str) -> tuple[AuthSession, User] | None:
        factory = self._session_factory()
        now = datetime.now(timezone.utc)
        async with factory() as session:
            stmt = (
                select(AuthSession, User)
                .join(User, User.id == AuthSession.user_id)
                .where(
                    AuthSession.token_hash == token_hash,
                    AuthSession.revoked_at.is_(None),
                    AuthSession.expires_at > now,
                    User.is_active.is_(True),
                )
            )
            row = (await session.execute(stmt)).first()
            return (row[0], row[1]) if row else None

    async def revoke_auth_session(self, token_hash: str) -> None:
        factory = self._session_factory()
        async with factory() as session:
            result = await session.execute(
                select(AuthSession).where(AuthSession.token_hash == token_hash)
            )
            auth_session = result.scalar_one_or_none()
            if auth_session and auth_session.revoked_at is None:
                auth_session.revoked_at = datetime.now(timezone.utc)
                await session.commit()

    # --- Documents & Chunks ---

    async def get_document_by_hash(self, content_hash: str) -> DocumentRecord | None:
        factory = self._session_factory()
        async with factory() as session:
            stmt = (
                select(Document, func.count(DocumentChunk.id).label("chunk_count"))
                .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
                .where(Document.content_hash == content_hash)
                .group_by(Document.id)
            )
            row = (await session.execute(stmt)).first()
            if not row:
                return None
            doc, chunk_count = row
            return DocumentRecord(
                id=doc.id,
                title=doc.title,
                source_uri=doc.source_uri,
                status=doc.status,
                embedding_model=doc.embedding_model,
                chunk_count=int(chunk_count),
                error_message=doc.error_message,
                created_at=doc.created_at,
            )

    async def create_document(
        self,
        title: str,
        source_uri: str | None,
        content_hash: str,
        embedding_model: str,
        owner_id: UUID | None = None,
        tenant_id: str = "default",
    ) -> DocumentRecord:
        factory = self._session_factory()
        async with factory() as session:
            doc = Document(
                owner_id=owner_id,
                tenant_id=tenant_id,
                title=title,
                source_uri=source_uri,
                content_hash=content_hash,
                embedding_model=embedding_model,
                status="processing",
            )
            session.add(doc)
            await session.commit()
            await session.refresh(doc)
            return DocumentRecord(
                id=doc.id,
                title=doc.title,
                source_uri=doc.source_uri,
                status=doc.status,
                embedding_model=doc.embedding_model,
                chunk_count=0,
                error_message=doc.error_message,
                created_at=doc.created_at,
            )

    async def mark_document_indexed(
        self,
        document_id: UUID,
        chunks: list[dict[str, Any]],
    ) -> DocumentRecord:
        factory = self._session_factory()
        async with factory() as session:
            for chunk in chunks:
                session.add(
                    DocumentChunk(
                        id=chunk["chunk_id"],
                        document_id=document_id,
                        chunk_index=chunk["chunk_index"],
                        weaviate_uuid=chunk["weaviate_uuid"],
                        token_count=chunk["token_count"],
                    )
                )
            doc = await session.get(Document, document_id)
            if doc is None:
                raise RuntimeError(f"Document {document_id} not found")
            doc.status = "indexed"
            doc.error_message = None
            await session.commit()
            await session.refresh(doc)
            return DocumentRecord(
                id=doc.id,
                title=doc.title,
                source_uri=doc.source_uri,
                status=doc.status,
                embedding_model=doc.embedding_model,
                chunk_count=len(chunks),
                error_message=doc.error_message,
                created_at=doc.created_at,
            )

    async def mark_document_failed(self, document_id: UUID, error_message: str) -> None:
        factory = self._session_factory()
        async with factory() as session:
            doc = await session.get(Document, document_id)
            if doc is not None:
                doc.status = "failed"
                doc.error_message = error_message[:1000]
                await session.commit()

    async def list_documents(self, tenant_id: str | None = None) -> list[DocumentRecord]:
        factory = self._session_factory()
        async with factory() as session:
            stmt = (
                select(Document, func.count(DocumentChunk.id).label("chunk_count"))
                .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
                .group_by(Document.id)
                .order_by(Document.created_at.desc())
            )
            if tenant_id:
                stmt = stmt.where(Document.tenant_id == tenant_id)
            rows = (await session.execute(stmt)).all()
            return [
                DocumentRecord(
                    id=doc.id,
                    title=doc.title,
                    source_uri=doc.source_uri,
                    status=doc.status,
                    embedding_model=doc.embedding_model,
                    chunk_count=int(chunk_count),
                    error_message=doc.error_message,
                    created_at=doc.created_at,
                )
                for doc, chunk_count in rows
            ]

    async def delete_document(self, document_id: UUID, tenant_id: str | None = None) -> bool:
        factory = self._session_factory()
        async with factory() as session:
            stmt = delete(Document).where(Document.id == document_id)
            if tenant_id:
                stmt = stmt.where(Document.tenant_id == tenant_id)
            stmt = stmt.returning(Document.id)
            deleted = (await session.execute(stmt)).first()
            await session.commit()
            return deleted is not None

    # --- Chat Sessions & Messages ---

    async def ensure_chat_session(
        self,
        session_id: UUID | None,
        title: str,
        user_id: UUID | None = None,
        tenant_id: str = "default",
    ) -> UUID:
        factory = self._session_factory()
        async with factory() as session:
            if session_id is not None:
                existing = await session.get(ChatSession, session_id)
                if existing is not None:
                    return existing.id
                chat_session = ChatSession(
                    id=session_id,
                    user_id=user_id,
                    tenant_id=tenant_id,
                    title=title[:120],
                )
            else:
                chat_session = ChatSession(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    title=title[:120],
                )
            session.add(chat_session)
            await session.commit()
            await session.refresh(chat_session)
            return chat_session.id

    async def save_chat_message(
        self,
        session_id: UUID,
        role: str,
        content: str,
        citations: list[Citation] | None = None,
    ) -> UUID:
        factory = self._session_factory()
        async with factory() as session:
            msg = ChatMessage(
                session_id=session_id,
                role=role,
                content=content,
                citations=[c.model_dump() for c in (citations or [])],
            )
            session.add(msg)
            await session.commit()
            await session.refresh(msg)
            return msg.id
