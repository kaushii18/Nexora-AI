"""Chat endpoint route."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.schemas.chat import ChatRequest, ChatResponse, ChatSource, ErrorResponse
from app.services.ai import AIProvider, get_ai_provider
from app.services.chat import DEFAULT_SEARCH_MAX_RESULTS, process_chat_message
from app.services.search import SearchProvider, get_search_provider

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Generate an AI chat reply",
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid request sent to AI provider",
        },
        429: {
            "model": ErrorResponse,
            "description": "AI or search provider rate limit exceeded",
        },
        502: {
            "model": ErrorResponse,
            "description": "Upstream AI or search provider error",
        },
        503: {
            "model": ErrorResponse,
            "description": "AI or search provider unavailable or unconfigured",
        },
        504: {
            "model": ErrorResponse,
            "description": "AI or search provider request timed out",
        },
    },
)
async def chat(
    request: Request,
    payload: ChatRequest,
    provider: Annotated[AIProvider, Depends(get_ai_provider)],
    search_provider: Annotated[SearchProvider, Depends(get_search_provider)],
) -> ChatResponse:
    """Classify a message, run web search when needed, and return an AI reply."""
    settings = getattr(request.app.state, "settings", None)
    search_max_results = (
        settings.search_max_results
        if settings is not None and hasattr(settings, "search_max_results")
        else DEFAULT_SEARCH_MAX_RESULTS
    )
    orchestration = await process_chat_message(
        message=payload.message,
        history=payload.history,
        ai_provider=provider,
        search_provider=search_provider,
        search_max_results=search_max_results,
        system_prompt=payload.system_prompt,
        temperature=payload.temperature,
        max_output_tokens=payload.max_output_tokens,
    )
    result = orchestration.chat_result
    return ChatResponse(
        reply=result.reply,
        provider=result.provider,
        model=result.model,
        usage=result.usage,
        sources=[
            ChatSource(
                id=source.id,
                title=source.title,
                url=source.url,
                published_date=source.published_date,
            )
            for source in orchestration.sources
        ],
    )
