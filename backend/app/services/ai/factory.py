"""Registry and factory for pluggable AI providers."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Request

from app.core.config import Settings
from app.core.exceptions import AIConfigurationError
from app.services.ai.base import AIProvider
from app.services.ai.gemini import GeminiProvider

ProviderBuilder = Callable[[Settings], AIProvider]

_PROVIDER_REGISTRY: dict[str, ProviderBuilder] = {}


def register_provider(name: str, builder: ProviderBuilder) -> None:
    """Register a builder function for an AI provider name."""
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Provider name must not be empty.")
    _PROVIDER_REGISTRY[normalized] = builder


def list_registered_providers() -> list[str]:
    """Return sorted names of all registered AI providers."""
    return sorted(_PROVIDER_REGISTRY)


def _build_gemini_provider(settings: Settings) -> AIProvider:
    return GeminiProvider(
        api_key=settings.get_gemini_api_key(),
        model=settings.gemini_model,
        timeout_seconds=settings.ai_timeout_seconds,
        default_system_prompt=settings.gemini_system_prompt,
        default_temperature=settings.gemini_temperature,
        default_max_output_tokens=settings.gemini_max_output_tokens,
    )


register_provider("gemini", _build_gemini_provider)


def create_ai_provider(settings: Settings) -> AIProvider:
    """Instantiate the configured AI provider from application settings."""
    provider_name = settings.ai_provider.strip().lower()
    builder = _PROVIDER_REGISTRY.get(provider_name)
    if builder is None:
        supported = ", ".join(list_registered_providers()) or "none"
        raise AIConfigurationError(
            f"Unsupported AI provider '{provider_name}'. Supported providers: {supported}.",
            code="unsupported_ai_provider",
        )
    return builder(settings)


def get_ai_provider(request: Request) -> AIProvider:
    """FastAPI dependency returning the app-scoped AIProvider instance."""
    provider: AIProvider | None = getattr(request.app.state, "ai_provider", None)
    if provider is None:
        settings: Settings = request.app.state.settings
        provider = create_ai_provider(settings)
        request.app.state.ai_provider = provider
    return provider
