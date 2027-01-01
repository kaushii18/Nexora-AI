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
    get_search_provider,
    list_registered_search_providers,
    register_search_provider,
)
from app.services.search.tavily import (
    SearchAuthenticationError,
    SearchConfigurationError,
    SearchError,
    SearchProviderError,
    SearchRateLimitError,
    SearchResponseError,
    SearchTimeoutError,
    TavilySearchProvider,
)

__all__ = [
    "MAX_SEARCH_RESULTS",
    "NullSearchProvider",
    "SearchAuthenticationError",
    "SearchConfigurationError",
    "SearchError",
    "SearchProvider",
    "SearchProviderError",
    "SearchRateLimitError",
    "SearchResponse",
    "SearchResponseError",
    "SearchResult",
    "SearchTimeoutError",
    "TavilySearchProvider",
    "UnknownSearchProviderError",
    "create_search_provider",
    "get_search_provider",
    "list_registered_search_providers",
    "register_search_provider",
    "validate_max_results",
    "validate_query",
]
