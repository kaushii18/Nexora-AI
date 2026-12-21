"""Health check route."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.services.ai import AIProvider, get_ai_provider

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Non-sensitive service health status."""

    status: str
    provider: str
    model: str
    configured: bool


@router.get("/health", response_model=HealthResponse, summary="Check backend health")
async def health(
    provider: Annotated[AIProvider, Depends(get_ai_provider)],
) -> HealthResponse:
    """Return service status and active AI provider metadata without secrets."""
    return HealthResponse(
        status="ok",
        provider=provider.provider_name,
        model=provider.model_name,
        configured=provider.is_configured,
    )
