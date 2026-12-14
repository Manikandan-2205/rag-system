"""Health check endpoint verifying Neon PostgreSQL and Weaviate Cloud."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.models.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Check Neon PostgreSQL and Weaviate Cloud connectivity."""
    neon_status = await request.app.state.neon.check_health()
    weaviate_status = await request.app.state.weaviate.check_health()
    overall = "healthy" if (neon_status.ok and weaviate_status.ok) else "degraded"
    return HealthResponse(
        status=overall,
        neon=neon_status,
        weaviate=weaviate_status,
    )
