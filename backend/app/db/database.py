"""SQLAlchemy 2.0 async engine, session factory, and table creation helpers."""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.db.models import Base

logger = logging.getLogger(__name__)


def to_sqlalchemy_async_url(database_url: str) -> str:
    """Convert standard postgresql:// URL to postgresql+psycopg:// for SQLAlchemy async."""
    url = database_url.strip()
    if url.startswith("postgresql+psycopg://"):
        return url
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    return url


class DatabaseManager:
    """Manages SQLAlchemy async engine and session lifecycle."""

    def __init__(self, database_url: str) -> None:
        self._raw_url = database_url.strip()
        self.engine: AsyncEngine | None = None
        self.session_factory: async_sessionmaker[AsyncSession] | None = None

    async def connect(self, auto_create_tables: bool = True) -> None:
        """Create async engine and optionally ensure all SQLAlchemy tables exist."""
        if not self._raw_url:
            logger.warning("NEON_DATABASE_URL is not set; SQLAlchemy engine not started.")
            return

        async_url = to_sqlalchemy_async_url(self._raw_url)
        self.engine = create_async_engine(
            async_url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
        )
        self.session_factory = async_sessionmaker(
            self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        if auto_create_tables:
            await self.create_tables()
        logger.info("SQLAlchemy async engine connected.")

    async def create_tables(self) -> None:
        """Create all tables defined in SQLAlchemy metadata."""
        if self.engine is None:
            raise RuntimeError("Database engine is not initialized.")
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Verified/created SQLAlchemy database tables.")

    async def close(self) -> None:
        """Dispose of the SQLAlchemy async engine."""
        if self.engine is not None:
            await self.engine.dispose()
            self.engine = None
            self.session_factory = None
            logger.info("SQLAlchemy async engine disposed.")
