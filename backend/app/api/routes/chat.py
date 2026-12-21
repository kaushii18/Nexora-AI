"""Chat endpoint route."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.schemas.chat import ChatRequest, ChatResponse, ErrorResponse
from app.services.ai import AIProvider, get_ai_provider

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Generate an AI chat reply",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request sent to AI provider"},
        429: {"model": ErrorResponse, "description": "AI provider rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "Upstream AI provider error"},
        503: {"model": ErrorResponse, "description": "AI provider unavailable or unconfigured"},
        504: {"model": ErrorResponse, "description": "AI provider request timed out"},
    },
)
async def chat(
    payload: ChatRequest,
    provider: Annotated[AIProvider, Depends(get_ai_provider)],
) -> ChatResponse:
    """Send a user message and optional conversation history to the active AI provider."""
    result = await provider.generate_chat_response(
        message=payload.message,
        history=payload.history,
        system_prompt=payload.system_prompt,
        temperature=payload.temperature,
        max_output_tokens=payload.max_output_tokens,
    )
    return ChatResponse(
        reply=result.reply,
        provider=result.provider,
        model=result.model,
        usage=result.usage,
    )
