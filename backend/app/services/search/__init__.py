"""Search provider abstractions, registry, and built-in implementations."""

from app.services.search.base import (
    MAX_SEARCH_RESULTS,
    SearchProvider,
    SearchResponse,
    SearchResult,
    validate_max_results,
    validate_query,
)
from app.services.search.factory import (
    NullSearchProvider,
    UnknownSearchProviderError,
    create_search_provider,
    list_registered_search_providers,
    register_search_provider,
)

__all__ = [
    "MAX_SEARCH_RESULTS",
    "NullSearchProvider",
    "SearchProvider",
    "SearchResponse",
    "SearchResult",
    "UnknownSearchProviderError",
    "create_search_provider",
    "list_registered_search_providers",
    "register_search_provider",
    "validate_max_results",
    "validate_query",
]
