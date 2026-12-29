"""Unit tests for the Tavily web search provider and its settings integration."""

from __future__ import annotations

import asyncio
import json
import logging
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.search import (
    NullSearchProvider,
    SearchAuthenticationError,
    SearchConfigurationError,
    SearchProvider,
    SearchProviderError,
    SearchRateLimitError,
    SearchResponse,
    SearchResponseError,
    SearchResult,
    SearchTimeoutError,
    TavilySearchProvider,
    create_search_provider,
    list_registered_search_providers,
)
from app.services.search.tavily import (
    TAVILY_MAX_RESULTS_LIMIT,
    TAVILY_SEARCH_DEPTH,
    TAVILY_SEARCH_URL,
)

FAKE_API_KEY = "tvly-test-super-secret-key-987654"


def _make_mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# Metadata, configuration, and input validation
# ---------------------------------------------------------------------------


def test_tavily_provider_metadata_and_is_configured() -> None:
    configured = TavilySearchProvider(api_key=FAKE_API_KEY)
    assert isinstance(configured, SearchProvider)
    assert configured.provider_name == "tavily"
    assert configured.is_configured is True

    for missing in (None, "", "   "):
        unconfigured = TavilySearchProvider(api_key=missing)
        assert unconfigured.is_configured is False


@pytest.mark.parametrize(
    "bad_timeout", [0, -1.5, float("nan"), float("inf"), True, "5"]
)
def test_tavily_provider_rejects_invalid_timeout(bad_timeout: object) -> None:
    with pytest.raises(SearchConfigurationError, match="SEARCH_TIMEOUT_SECONDS"):
        TavilySearchProvider(
            api_key=FAKE_API_KEY,
            timeout_seconds=bad_timeout,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_url", ["", "api.tavily.com/search", "ftp://example.com"])
def test_tavily_provider_rejects_invalid_base_url(bad_url: str) -> None:
    with pytest.raises(SearchConfigurationError, match="endpoint URL"):
        TavilySearchProvider(api_key=FAKE_API_KEY, base_url=bad_url)


def test_tavily_search_without_api_key_raises_configuration_error() -> None:
    called = False

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"results": []})

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=None, client=client)
            with pytest.raises(SearchConfigurationError, match="TAVILY_API_KEY"):
                await provider.search("latest python release")

    asyncio.run(_run())
    assert called is False


def test_tavily_validates_query_and_max_results_before_request() -> None:
    called = False

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"results": []})

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(ValueError, match="query"):
                await provider.search("   ")
            with pytest.raises(ValueError, match="max_results"):
                await provider.search("nexora ai", max_results=0)
            with pytest.raises(ValueError, match="max_results"):
                await provider.search("nexora ai", max_results=True)

    asyncio.run(_run())
    assert called is False


# ---------------------------------------------------------------------------
# Successful responses and result mapping
# ---------------------------------------------------------------------------


def test_tavily_successful_search_request_and_mapping() -> None:
    captured_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "query": "FastAPI async guide",
                "results": [
                    {
                        "title": "  FastAPI Docs  ",
                        "url": "https://www.fastapi.tiangolo.com/async/",
                        "content": "  Async support in FastAPI.  ",
                        "published_date": "  2026-12-01T10:00:00Z  ",
                        "score": 0.94,
                    },
                    {
                        "title": "Python Asyncio",
                        "url": "https://docs.python.org/3/library/asyncio.html",
                        "content": "Concurrency with async/await.",
                        "published_date": "   ",
                    },
                    {
                        "title": "Third Result",
                        "url": "https://example.org/third",
                        "content": "Should be excluded by limit=2.",
                        "published_date": 12345,
                    },
                ],
            },
        )

    async def _run() -> SearchResponse:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            return await provider.search("  FastAPI async guide  ", max_results=2)

    response = asyncio.run(_run())

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.method == "POST"
    assert str(req.url) == TAVILY_SEARCH_URL
    assert FAKE_API_KEY not in str(req.url)
    assert req.headers["authorization"] == f"Bearer {FAKE_API_KEY}"

    sent_body = json.loads(req.content)
    assert sent_body == {
        "query": "FastAPI async guide",
        "search_depth": TAVILY_SEARCH_DEPTH,
        "max_results": 2,
        "include_published_date": True,
    }
    assert sent_body["search_depth"] == "basic"

    assert isinstance(response, SearchResponse)
    assert response.provider == "tavily"
    assert len(response.results) == 2

    first, second = response.results
    assert isinstance(first, SearchResult)
    assert first.title == "FastAPI Docs"
    assert first.url == "https://www.fastapi.tiangolo.com/async/"
    assert first.snippet == "Async support in FastAPI."
    assert first.source == "fastapi.tiangolo.com"
    assert first.published_date == "2026-12-01T10:00:00Z"

    assert second.title == "Python Asyncio"
    assert second.url == "https://docs.python.org/3/library/asyncio.html"
    assert second.snippet == "Concurrency with async/await."
    assert second.source == "docs.python.org"
    assert second.published_date is None


def test_tavily_caps_outbound_max_results_to_provider_limit() -> None:
    sent_bodies: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"results": []})

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            await provider.search("broad query", max_results=50)

    asyncio.run(_run())
    assert sent_bodies[0]["max_results"] == TAVILY_MAX_RESULTS_LIMIT


def test_tavily_empty_results_response() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"query": "obscure", "results": []})

    async def _run() -> SearchResponse:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            return await provider.search("obscure")

    response = asyncio.run(_run())
    assert response.provider == "tavily"
    assert response.results == ()


def test_tavily_non_string_published_date_normalizes_to_none() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Valid",
                        "url": "https://example.com/article",
                        "content": "Valid snippet.",
                        "published_date": 20261229,
                    }
                ]
            },
        )

    async def _run() -> SearchResponse:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            return await provider.search("valid")

    response = asyncio.run(_run())
    assert response.results[0].published_date is None


# ---------------------------------------------------------------------------
# HTTP errors, malformed payloads, timeouts, and network failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [401, 403])
def test_tavily_authentication_error_hides_secret(
    status_code: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"detail": f"Invalid token {FAKE_API_KEY}"},
        )

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(SearchAuthenticationError) as exc_info:
                await provider.search("test")
            assert FAKE_API_KEY not in str(exc_info.value)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(_run())
    assert FAKE_API_KEY not in caplog.text


def test_tavily_rate_limit_error() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "Rate limit exceeded"})

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(SearchRateLimitError) as exc_info:
                await provider.search("test")
            assert exc_info.value.status_code == 429

    asyncio.run(_run())


@pytest.mark.parametrize("status_code", [408, 504])
def test_tavily_http_timeout_status(status_code: int) -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="timeout")

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(SearchTimeoutError):
                await provider.search("test")

    asyncio.run(_run())


@pytest.mark.parametrize("status_code", [400, 422, 500, 502, 503])
def test_tavily_server_and_http_errors(status_code: int) -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": "Upstream failure"})

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(SearchProviderError):
                await provider.search("test")

    asyncio.run(_run())


def test_tavily_invalid_json_response() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(SearchResponseError, match="JSON"):
                await provider.search("test")

    asyncio.run(_run())


@pytest.mark.parametrize(
    "payload",
    [
        ["not-a-dict"],
        {},
        {"results": "not-a-list"},
        {"results": ["not-a-dict"]},
        {"results": [{"title": "Only title"}]},
        {
            "results": [
                {"title": "   ", "url": "https://example.com", "content": "Snippet"}
            ]
        },
        {
            "results": [
                {"title": "Title", "url": "ftp://example.com", "content": "Snippet"}
            ]
        },
        {"results": [{"title": "Title", "url": "https://example.com", "content": ""}]},
    ],
)
def test_tavily_malformed_response_fields(payload: object) -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(SearchResponseError):
                await provider.search("test")

    asyncio.run(_run())


@pytest.mark.parametrize(
    "timeout_exc_cls",
    [httpx.ReadTimeout, httpx.ConnectTimeout],
)
def test_tavily_request_timeout_hides_secret(
    timeout_exc_cls: type[httpx.TimeoutException],
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        raise timeout_exc_cls(f"timed out {FAKE_API_KEY}", request=request)

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(
                api_key=FAKE_API_KEY,
                timeout_seconds=2.0,
                client=client,
            )
            with pytest.raises(SearchTimeoutError) as exc_info:
                await provider.search("test")
            assert FAKE_API_KEY not in str(exc_info.value)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(_run())
    assert FAKE_API_KEY not in caplog.text


def test_tavily_connection_failure_hides_secret(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed {FAKE_API_KEY}", request=request)

    async def _run() -> None:
        async with _make_mock_client(_handler) as client:
            provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=client)
            with pytest.raises(SearchProviderError) as exc_info:
                await provider.search("test")
            assert FAKE_API_KEY not in str(exc_info.value)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(_run())
    assert FAKE_API_KEY not in caplog.text


# ---------------------------------------------------------------------------
# Lifecycle, settings, and factory registration
# ---------------------------------------------------------------------------


def test_tavily_aclose_is_idempotent_for_owned_client() -> None:
    provider = TavilySearchProvider(api_key=FAKE_API_KEY)
    fake_client = AsyncMock(spec=httpx.AsyncClient)
    provider._client = fake_client
    provider._owns_client = True

    async def _run() -> None:
        await provider.aclose()
        await provider.aclose()

    asyncio.run(_run())
    fake_client.aclose.assert_awaited_once()


def test_tavily_aclose_does_not_close_injected_client() -> None:
    fake_client = AsyncMock(spec=httpx.AsyncClient)
    provider = TavilySearchProvider(api_key=FAKE_API_KEY, client=fake_client)

    asyncio.run(provider.aclose())
    fake_client.aclose.assert_not_awaited()


def test_settings_search_configuration_defaults_and_normalization() -> None:
    default_settings = Settings(_env_file=None)
    assert default_settings.search_timeout_seconds == 10.0
    assert default_settings.tavily_api_key is None
    assert default_settings.get_tavily_api_key() is None

    blank_key_settings = Settings(_env_file=None, tavily_api_key="   ")
    assert blank_key_settings.tavily_api_key is None
    assert blank_key_settings.get_tavily_api_key() is None

    configured = Settings(
        _env_file=None,
        tavily_api_key=f"  {FAKE_API_KEY}  ",
        search_timeout_seconds=12.5,
    )
    assert configured.get_tavily_api_key() == FAKE_API_KEY
    assert configured.search_timeout_seconds == 12.5
    assert FAKE_API_KEY not in repr(configured.tavily_api_key)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, search_timeout_seconds=0)


def test_tavily_is_registered_and_created_from_settings() -> None:
    registered = list_registered_search_providers()
    assert "tavily" in registered
    assert "none" in registered

    assert isinstance(create_search_provider("none"), NullSearchProvider)
    assert isinstance(create_search_provider("disabled"), NullSearchProvider)

    fake_settings = Settings(
        _env_file=None,
        tavily_api_key=FAKE_API_KEY,
        search_timeout_seconds=7.5,
    )
    with patch("app.services.search.factory.get_settings", return_value=fake_settings):
        provider = create_search_provider("  TaViLy ")

    assert isinstance(provider, TavilySearchProvider)
    assert provider.provider_name == "tavily"
    assert provider.is_configured is True
    assert provider._timeout_seconds == 7.5
