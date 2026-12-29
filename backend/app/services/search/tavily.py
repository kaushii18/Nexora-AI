"""Tavily web search provider backed by async httpx requests."""

from __future__ import annotations

import logging
import math
from urllib.parse import urlsplit

import httpx

from app.services.search.base import (
    SearchProvider,
    SearchResponse,
    SearchResult,
    validate_max_results,
    validate_query,
)

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
DEFAULT_TAVILY_TIMEOUT_SECONDS = 10.0
DEFAULT_TAVILY_CONNECT_TIMEOUT_SECONDS = 5.0
TAVILY_MAX_RESULTS_LIMIT = 20
TAVILY_SEARCH_DEPTH = "basic"


class SearchError(Exception):
    """Base exception for search provider failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "search_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class SearchConfigurationError(SearchError):
    """Raised when a search provider is missing required configuration."""

    def __init__(self, message: str, *, code: str = "search_not_configured") -> None:
        super().__init__(message, status_code=503, code=code)


class SearchAuthenticationError(SearchError):
    """Raised when search provider credentials are rejected."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "search_authentication_error",
    ) -> None:
        super().__init__(message, status_code=502, code=code)


class SearchRateLimitError(SearchError):
    """Raised when search provider rate limits or quotas are exceeded."""

    def __init__(self, message: str, *, code: str = "search_rate_limit") -> None:
        super().__init__(message, status_code=429, code=code)


class SearchTimeoutError(SearchError):
    """Raised when a search provider request exceeds its timeout."""

    def __init__(self, message: str, *, code: str = "search_timeout") -> None:
        super().__init__(message, status_code=504, code=code)


class SearchResponseError(SearchError):
    """Raised when a search provider returns invalid or malformed data."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "search_invalid_response",
    ) -> None:
        super().__init__(message, status_code=502, code=code)


class SearchProviderError(SearchError):
    """Raised for unexpected upstream HTTP or network failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "search_provider_error",
    ) -> None:
        super().__init__(message, status_code=status_code, code=code)


def _validate_timeout(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SearchConfigurationError(f"{label} must be a positive finite number.")
    as_float = float(value)
    if not math.isfinite(as_float) or as_float <= 0.0:
        raise SearchConfigurationError(f"{label} must be a positive finite number.")
    return as_float


def _validate_endpoint_url(value: object) -> str:
    if not isinstance(value, str):
        raise SearchConfigurationError("Tavily endpoint URL must be a string.")
    cleaned = value.strip()
    parts = urlsplit(cleaned)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise SearchConfigurationError(
            "Tavily endpoint URL must be an absolute http(s) URL."
        )
    return cleaned


def _extract_source_domain(url: str) -> str | None:
    hostname = urlsplit(url).hostname
    if not hostname:
        return None
    normalized = hostname.lower().removeprefix("www.")
    return normalized or None


def _extract_published_date(item: dict[str, object]) -> str | None:
    raw_date = item.get("published_date")
    if raw_date is None or not isinstance(raw_date, str):
        return None
    cleaned = raw_date.strip()
    return cleaned or None


def _parse_tavily_response(
    payload: object,
    *,
    limit: int,
    provider_name: str,
) -> SearchResponse:
    if not isinstance(payload, dict):
        raise SearchResponseError("Tavily returned an unexpected response format.")

    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise SearchResponseError("Tavily response is missing a valid 'results' list.")

    parsed_results: list[SearchResult] = []
    for item in raw_results[:limit]:
        if not isinstance(item, dict):
            raise SearchResponseError(
                "Tavily response contains a malformed result item."
            )
        title = item.get("title")
        url = item.get("url")
        snippet = item.get("content")
        published_date = _extract_published_date(item)

        try:
            source = _extract_source_domain(url) if isinstance(url, str) else None
            parsed_results.append(
                SearchResult(
                    title=title,  # type: ignore[arg-type]
                    url=url,  # type: ignore[arg-type]
                    snippet=snippet,  # type: ignore[arg-type]
                    source=source,
                    published_date=published_date,
                )
            )
        except ValueError as exc:
            raise SearchResponseError(
                "Tavily response contains invalid result fields."
            ) from exc

    return SearchResponse(results=tuple(parsed_results), provider=provider_name)


class TavilySearchProvider(SearchProvider):
    """SearchProvider implementation backed by the Tavily REST Search API."""

    def __init__(
        self,
        *,
        api_key: str | None,
        timeout_seconds: float = DEFAULT_TAVILY_TIMEOUT_SECONDS,
        connect_timeout_seconds: float | None = None,
        base_url: str = TAVILY_SEARCH_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        validated_timeout = _validate_timeout(timeout_seconds, "SEARCH_TIMEOUT_SECONDS")
        raw_connect_timeout = (
            min(validated_timeout, DEFAULT_TAVILY_CONNECT_TIMEOUT_SECONDS)
            if connect_timeout_seconds is None
            else connect_timeout_seconds
        )
        validated_connect_timeout = _validate_timeout(
            raw_connect_timeout, "SEARCH_CONNECT_TIMEOUT_SECONDS"
        )

        self._api_key = (
            api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        )
        self._timeout_seconds = validated_timeout
        self._connect_timeout_seconds = validated_connect_timeout
        self._timeout = httpx.Timeout(
            timeout=validated_timeout,
            connect=validated_connect_timeout,
            read=validated_timeout,
            write=validated_timeout,
            pool=validated_connect_timeout,
        )
        self._base_url = _validate_endpoint_url(base_url)
        self._client = client
        self._owns_client = client is None

    @property
    def provider_name(self) -> str:
        return "tavily"

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._owns_client = True
        return self._client

    def _map_http_status_error(self, status_code: int) -> SearchError:
        logger.warning("Tavily search API returned HTTP status %d", status_code)

        if status_code in (401, 403):
            return SearchAuthenticationError(
                "Tavily authentication failed. Check the backend TAVILY_API_KEY configuration."
            )
        if status_code == 429:
            return SearchRateLimitError(
                "Tavily rate limit or quota was exceeded. Please try again shortly."
            )
        if status_code in (408, 504):
            return SearchTimeoutError("The Tavily search request timed out.")
        if status_code in (400, 422):
            return SearchProviderError(
                "Tavily rejected the search request parameters.",
                status_code=502,
                code="search_bad_request",
            )
        if status_code >= 500:
            return SearchProviderError(
                "Tavily search service encountered a server error.",
                status_code=502,
                code="search_upstream_error",
            )
        return SearchProviderError(
            "Tavily search request failed.",
            status_code=502,
            code="search_provider_error",
        )

    async def search(self, query: str, max_results: int = 5) -> SearchResponse:
        cleaned_query = validate_query(query)
        limit = validate_max_results(max_results)

        if not self._api_key:
            raise SearchConfigurationError(
                "Tavily API key is not configured. Set TAVILY_API_KEY in the backend environment."
            )

        client = self._get_client()
        payload = {
            "query": cleaned_query,
            "search_depth": TAVILY_SEARCH_DEPTH,
            "max_results": min(limit, TAVILY_MAX_RESULTS_LIMIT),
            "include_published_date": True,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            response = await client.post(
                self._base_url,
                json=payload,
                headers=headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            logger.warning(
                "Tavily search request timed out after %.2fs",
                self._timeout_seconds,
            )
            raise SearchTimeoutError("The Tavily search request timed out.") from exc
        except httpx.RequestError as exc:
            logger.warning("Tavily search network error (%s)", type(exc).__name__)
            raise SearchProviderError(
                "Unable to reach the Tavily search service.",
                status_code=502,
                code="search_connection_error",
            ) from exc

        if response.status_code >= 400:
            raise self._map_http_status_error(response.status_code)

        try:
            data = response.json()
        except ValueError as exc:
            logger.warning("Tavily search returned invalid JSON")
            raise SearchResponseError(
                "Tavily returned an invalid JSON response."
            ) from exc

        return _parse_tavily_response(
            data,
            limit=limit,
            provider_name=self.provider_name,
        )

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            client = self._client
            self._client = None
            await client.aclose()
