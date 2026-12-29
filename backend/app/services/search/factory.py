"""Registry and factory for pluggable search providers."""

from __future__ import annotations

from collections.abc import Callable

from app.core.config import get_settings
from app.services.search.base import (
    SearchProvider,
    SearchResponse,
    validate_max_results,
    validate_query,
)
from app.services.search.tavily import TavilySearchProvider

SearchProviderBuilder = Callable[[], SearchProvider]

_SEARCH_REGISTRY: dict[str, SearchProviderBuilder] = {}

# Extra names that resolve to the disabled provider without registering aliases.
_SEARCH_PROVIDER_ALIASES: dict[str, str] = {"disabled": "none"}


class UnknownSearchProviderError(ValueError):
    """Raised when a search provider name is not present in the registry."""


class NullSearchProvider(SearchProvider):
    """Disabled search provider that performs no network activity."""

    @property
    def provider_name(self) -> str:
        return "none"

    @property
    def is_configured(self) -> bool:
        """The disabled provider needs no external configuration."""
        return True

    async def search(self, query: str, max_results: int = 5) -> SearchResponse:
        """Validate inputs and return an empty result set."""
        validate_query(query)
        validate_max_results(max_results)
        return SearchResponse(results=(), provider=self.provider_name)

    async def aclose(self) -> None:
        """Nothing to release; safe to call repeatedly."""
        return


def _normalize_provider_name(name: object) -> str:
    if not isinstance(name, str):
        raise ValueError("Search provider name must be a string.")  # noqa: TRY004
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Search provider name must not be empty.")
    return normalized


def _build_null_search_provider() -> SearchProvider:
    return NullSearchProvider()


def _build_tavily_search_provider() -> SearchProvider:
    settings = get_settings()
    return TavilySearchProvider(
        api_key=settings.get_tavily_api_key(),
        timeout_seconds=settings.search_timeout_seconds,
    )


def register_search_provider(
    name: str,
    builder: SearchProviderBuilder,
    *,
    replace: bool = False,
) -> None:
    """Register a builder for a search provider name.

    Names are normalized with ``strip().lower()``. Duplicate registrations
    raise :class:`ValueError` unless ``replace`` is explicitly true.
    """
    normalized = _normalize_provider_name(name)
    if not callable(builder):
        raise ValueError(  # noqa: TRY004
            "Search provider builder must be callable."
        )
    if normalized in _SEARCH_REGISTRY and not replace:
        raise ValueError(f"Search provider '{normalized}' is already registered.")
    _SEARCH_REGISTRY[normalized] = builder


def list_registered_search_providers() -> list[str]:
    """Return sorted names of all registered search providers."""
    return sorted(_SEARCH_REGISTRY)


def create_search_provider(name: str) -> SearchProvider:
    """Instantiate the registered search provider for ``name``.

    Names are normalized, and the 'disabled' alias resolves to the built-in
    'none' provider. Unknown names raise :class:`UnknownSearchProviderError`
    rather than falling back to another provider.
    """
    normalized = _normalize_provider_name(name)
    normalized = _SEARCH_PROVIDER_ALIASES.get(normalized, normalized)
    builder = _SEARCH_REGISTRY.get(normalized)
    if builder is None:
        supported = ", ".join(list_registered_search_providers()) or "none"
        raise UnknownSearchProviderError(
            f"Unsupported search provider '{normalized}'. "
            f"Supported providers: {supported}."
        )
    provider = builder()
    if not isinstance(provider, SearchProvider):
        raise ValueError(  # noqa: TRY004
            f"Search provider builder for '{normalized}' did not return a "
            "SearchProvider instance."
        )
    return provider


register_search_provider("none", _build_null_search_provider)
register_search_provider("tavily", _build_tavily_search_provider)
