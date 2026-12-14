"""FastAPI application entrypoint with lifespan-managed Neon, Weaviate, LangGraph, and cache."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import auth, chat, documents, health
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.neon import NeonRepository
from app.db.weaviate_client import WeaviateRepository
from app.services.cache import RagCacheManager
from app.services.embeddings import EmbeddingClient
from app.services.ingestion import IngestionService
from app.services.llm import LLMClient
from app.services.rag_graph import LangGraphRagOrchestrator
from app.services.rag_pipeline import RagPipeline
from app.services.retriever import RetrieverService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanly tear down database pools, cache, and service clients."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    neon_repo = NeonRepository(settings.NEON_DATABASE_URL)
    weaviate_repo = WeaviateRepository(
        url=settings.WEAVIATE_URL,
        api_key=settings.WEAVIATE_API_KEY,
        collection_name=settings.WEAVIATE_COLLECTION,
    )
    await neon_repo.connect(auto_create_tables=True)
    await weaviate_repo.connect()

    cache_manager = RagCacheManager()
    embedding_client = EmbeddingClient(
        base_url=settings.EMBEDDING_BASE_URL,
        api_key=settings.EMBEDDING_API_KEY,
        model=settings.EMBEDDING_MODEL,
        dimensions=settings.EMBEDDING_DIMENSIONS,
        cache=cache_manager,
    )
    llm_client = LLMClient(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        model=settings.LLM_MODEL,
        fallback_model=settings.LLM_FALLBACK_MODEL,
    )
    retriever = RetrieverService(
        settings=settings,
        embedding_client=embedding_client,
        weaviate_repo=weaviate_repo,
    )
    ingestion = IngestionService(
        settings=settings,
        neon_repo=neon_repo,
        weaviate_repo=weaviate_repo,
        embedding_client=embedding_client,
        cache=cache_manager,
    )
    rag_pipeline = RagPipeline(
        neon_repo=neon_repo,
        retriever=retriever,
        llm_client=llm_client,
    )
    rag_graph = LangGraphRagOrchestrator(
        settings=settings,
        retriever=retriever,
        cache=cache_manager,
    )

    app.state.settings = settings
    app.state.neon = neon_repo
    app.state.weaviate = weaviate_repo
    app.state.cache = cache_manager
    app.state.ingestion = ingestion
    app.state.rag_pipeline = rag_pipeline
    app.state.rag_graph = rag_graph

    try:
        yield
    finally:
        await weaviate_repo.close()
        await neon_repo.close()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="Production RAG API",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    return app


app = create_app()
