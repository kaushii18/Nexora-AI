"""AI provider abstractions, registry, and built-in implementations."""

from app.services.ai.base import AIProvider, ChatResult
from app.services.ai.factory import (
    create_ai_provider,
    get_ai_provider,
    list_registered_providers,
    register_provider,
)
from app.services.ai.gemini import GeminiProvider

__all__ = [
    "AIProvider",
    "ChatResult",
    "GeminiProvider",
    "create_ai_provider",
    "get_ai_provider",
    "list_registered_providers",
    "register_provider",
]
