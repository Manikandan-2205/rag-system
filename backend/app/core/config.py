"""Typed application settings loaded from .env and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    """Application configuration."""

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_ENV_PATH), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    ALLOWED_ORIGINS: str = "http://localhost:5173"

    # Session & Authorization
    AUTH_SECRET_KEY: str = "change-me-in-production-use-32-plus-bytes-secret"
    AUTH_SESSION_TTL_HOURS: int = 72
    AUTH_REQUIRED: bool = False

    # Neon PostgreSQL
    NEON_DATABASE_URL: str = ""

    # Weaviate Cloud
    WEAVIATE_URL: str = ""
    WEAVIATE_API_KEY: str = ""
    WEAVIATE_COLLECTION: str = "KnowledgeChunk"

    # Chat LLM
    LLM_PROVIDER: str = "openrouter"
    LLM_BASE_URL: str = "https://openrouter.ai/api/v1"
    LLM_API_KEY: str = ""
    LLM_MODEL: str = "openrouter/free"
    LLM_FALLBACK_MODEL: str = "google/gemma-4-31b-it:free"

    # Symmetric Embedding Model
    EMBEDDING_PROVIDER: str = "openrouter"
    EMBEDDING_BASE_URL: str = "https://openrouter.ai/api/v1"
    EMBEDDING_API_KEY: str = ""
    EMBEDDING_MODEL: str = "nvidia/nemotron-3.5-embed-1b"
    EMBEDDING_DIMENSIONS: int = 2048

    # Optional Reranker
    RERANK_ENABLED: bool = False
    RERANK_MODEL: str = "nvidia/nemotron-3.5-rerank-8b"
    RERANK_CANDIDATES: int = 20

    # Retrieval & Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 150
    HYBRID_ALPHA: float = 0.7
    TOP_K: int = 5

    @property
    def allowed_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
