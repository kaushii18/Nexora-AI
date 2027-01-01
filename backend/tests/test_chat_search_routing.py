"""Mocked tests for Task 4: query classification, search routing, and chat orchestration."""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import Sequence
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import _SECRET_FILTER, create_app
from app.schemas.chat import ChatMessage, UsageMetadata
from app.services.ai import AIProvider, ChatResult
from app.services.chat import ChatOrchestrationResult, process_chat_message
from app.services.search import (
    NullSearchProvider,
    SearchAuthenticationError,
    SearchConfigurationError,
    SearchError,
    SearchProvider,
    SearchRateLimitError,
    SearchResponse,
    SearchResult,
    SearchTimeoutError,
    TavilySearchProvider,
    create_search_provider,
)
from app.services.search.classifier import (
    ClassificationResult,
    QueryCategory,
    QueryClassifier,
    classify_query,
)


class StubAIProvider(AIProvider):
    """Stub AI provider recording generation and cleanup calls."""

    def __init__(
        self,
        *,
        result: ChatResult | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.generate_mock = AsyncMock(
            return_value=result
            or ChatResult(
                reply="Stub AI reply.",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                usage=UsageMetadata(
                    prompt_tokens=12,
                    completion_tokens=6,
                    total_tokens=18,
                ),
            )
        )
        self.aclose_mock = AsyncMock(side_effect=close_error)

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-3.5-flash-lite"

    @property
    def is_configured(self) -> bool:
        return True

    async def generate_chat_response(
        self,
        message: str,
        history: Sequence[ChatMessage] = (),
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> ChatResult:
        return await self.generate_mock(
            message=message,
            history=list(history),
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    async def aclose(self) -> None:
        await self.aclose_mock()


class StubSearchProvider(SearchProvider):
    """Stub search provider recording search and cleanup calls."""

    def __init__(
        self,
        *,
        name: str = "tavily",
        response: SearchResponse | None = None,
        error: Exception | None = None,
        close_error: Exception | None = None,
        configured: bool = True,
    ) -> None:
        self._name = name
        self._configured = configured
        default_response = SearchResponse(
            results=(
                SearchResult(
                    title="Example Result",
                    url="https://example.com/article",
                    snippet="Sensitive external snippet text.",
                    source="example.com",
                ),
            ),
            provider=name,
        )
        self.search_mock = AsyncMock(
            return_value=response if response is not None else default_response,
            side_effect=error,
        )
        self.aclose_mock = AsyncMock(side_effect=close_error)

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def search(self, query: str, max_results: int = 5) -> SearchResponse:
        return await self.search_mock(query, max_results=max_results)

    async def aclose(self) -> None:
        await self.aclose_mock()


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "app_env": "test",
        "gemini_api_key": "test-gemini-key-value",
        "tavily_api_key": "tvly-test-key-value",
        "search_provider": "tavily",
        "search_max_results": 4,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Configuration & factory settings isolation
# ---------------------------------------------------------------------------


def test_search_settings_defaults_and_validation() -> None:
    defaults = Settings(_env_file=None)
    assert defaults.search_provider == "tavily"
    assert defaults.search_max_results == 5

    normalized = Settings(
        _env_file=None,
        search_provider="  TaViLy  ",
        search_max_results=8,
    )
    assert normalized.search_provider == "tavily"
    assert normalized.search_max_results == 8

    for bad_provider in ("", "   "):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, search_provider=bad_provider)

    for bad_max in (0, -1, 51, True, False):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, search_max_results=bad_max)  # type: ignore[arg-type]


def test_create_search_provider_uses_injected_settings() -> None:
    injected = Settings(
        _env_file=None,
        tavily_api_key="tvly-injected-settings-key",
        search_timeout_seconds=6.5,
    )
    global_settings = Settings(
        _env_file=None,
        tavily_api_key=None,
        search_timeout_seconds=19.0,
    )

    with patch(
        "app.services.search.factory.get_settings",
        return_value=global_settings,
    ):
        provider = create_search_provider("tavily", settings=injected)

    assert isinstance(provider, TavilySearchProvider)
    assert provider.is_configured is True
    assert provider._timeout_seconds == 6.5


def test_create_app_uses_injected_settings_without_reading_global_settings() -> None:
    injected = _make_settings(
        tavily_api_key="tvly-app-injected-key-1234",
        search_timeout_seconds=4.5,
    )
    with patch(
        "app.services.search.factory.get_settings",
        side_effect=AssertionError("Must not call global get_settings()"),
    ):
        app = create_app(settings=injected, ai_provider=StubAIProvider())

    assert isinstance(app.state.search_provider, TavilySearchProvider)
    assert app.state.search_provider.is_configured is True
    assert app.state.search_provider._timeout_seconds == 4.5


# ---------------------------------------------------------------------------
# Routing behaviour across all verified classifier categories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "expected_category"),
    [
        ("Explain object-oriented programming.", QueryCategory.DIRECT),
        (
            "Write a Python script to fetch the current stock price.",
            QueryCategory.DIRECT,
        ),
    ],
)
def test_direct_and_suppressed_queries_do_not_call_search(
    message: str,
    expected_category: QueryCategory,
) -> None:
    classification = classify_query(message)
    assert classification.category is expected_category
    assert classification.needs_search is False

    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider()
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": message})

    assert response.status_code == 200
    search_stub.search_mock.assert_not_awaited()
    ai_stub.generate_mock.assert_awaited_once()
    assert set(response.json().keys()) == {"reply", "provider", "model", "usage"}


@pytest.mark.parametrize(
    ("message", "expected_category"),
    [
        ("Current ICC cricket score.", QueryCategory.CURRENT_INFO),
        ("What are the latest AI developments?", QueryCategory.NEWS),
        ("Research recent developments in quantum computing.", QueryCategory.NEWS),
        ("Find recent research papers about AI agents.", QueryCategory.RESEARCH),
        ("Give me sources for the latest Gemini updates.", QueryCategory.SOURCES),
    ],
)
def test_search_required_queries_call_search_once(
    message: str,
    expected_category: QueryCategory,
) -> None:
    classification = classify_query(message)
    assert classification.needs_search is True
    assert classification.category is expected_category

    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider()
    app = create_app(
        settings=_make_settings(search_max_results=3),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": f"  {message}  "})

    assert response.status_code == 200
    search_stub.search_mock.assert_awaited_once_with(message, max_results=3)
    ai_stub.generate_mock.assert_awaited_once()
    assert response.json() == {
        "reply": "Stub AI reply.",
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 6,
            "total_tokens": 18,
        },
    }


def test_overlong_query_does_not_trigger_search() -> None:
    prefix = "latest news "
    exact_message = f"{prefix}{'a' * (4_001 - len(prefix))}"
    assert len(exact_message) == 4_001

    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider()
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": exact_message})

    assert response.status_code == 200
    search_stub.search_mock.assert_not_awaited()
    ai_stub.generate_mock.assert_awaited_once()


def test_empty_search_results_still_completes_gemini_chat() -> None:
    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider(
        response=SearchResponse(results=(), provider="tavily")
    )
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "Current ICC cricket score."},
        )

    assert response.status_code == 200
    search_stub.search_mock.assert_awaited_once()
    ai_stub.generate_mock.assert_awaited_once()
    assert response.json()["reply"] == "Stub AI reply."


def test_null_search_provider_skips_search_call() -> None:
    ai_stub = StubAIProvider()
    null_provider = NullSearchProvider()
    app = create_app(
        settings=_make_settings(search_provider="none"),
        ai_provider=ai_stub,
        search_provider=null_provider,
    )

    with (
        patch.object(null_provider, "search", new_callable=AsyncMock) as search_spy,
        TestClient(app) as client,
    ):
        response = client.post(
            "/api/chat",
            json={"message": "What are the latest AI developments?"},
        )

    assert response.status_code == 200
    search_spy.assert_not_awaited()
    ai_stub.generate_mock.assert_awaited_once()


def test_orchestrator_retains_search_response_without_injecting_into_ai() -> None:
    ai_stub = StubAIProvider()
    expected_search = SearchResponse(
        results=(
            SearchResult(
                title="Live Score",
                url="https://example.com/score",
                snippet="Sensitive snippet that must not enter Gemini yet.",
                source="example.com",
            ),
        ),
        provider="tavily",
    )
    search_stub = StubSearchProvider(response=expected_search)

    result = asyncio.run(
        process_chat_message(
            message="Current ICC cricket score.",
            ai_provider=ai_stub,
            search_provider=search_stub,
            search_max_results=3,
        )
    )

    assert isinstance(result, ChatOrchestrationResult)
    assert result.classification.needs_search is True
    assert result.classification.category is QueryCategory.CURRENT_INFO
    assert result.search_response == expected_search
    assert result.chat_result.reply == "Stub AI reply."

    ai_kwargs = ai_stub.generate_mock.await_args.kwargs
    assert ai_kwargs["message"] == "Current ICC cricket score."
    assert ai_kwargs["system_prompt"] is None
    assert "Sensitive snippet" not in str(ai_kwargs)


def test_history_and_generation_options_forwarded_unchanged() -> None:
    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider()
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    payload = {
        "message": "What are the latest AI developments?",
        "history": [
            {"role": "user", "content": "Earlier user turn."},
            {"role": "assistant", "content": "Earlier assistant turn."},
        ],
        "system_prompt": "Keep it brief.",
        "temperature": 0.3,
        "max_output_tokens": 256,
    }

    with TestClient(app) as client:
        response = client.post("/api/chat", json=payload)

    assert response.status_code == 200
    search_stub.search_mock.assert_awaited_once()
    call_kwargs = ai_stub.generate_mock.await_args.kwargs
    assert call_kwargs["message"] == "What are the latest AI developments?"
    assert [
        {"role": item.role, "content": item.content} for item in call_kwargs["history"]
    ] == payload["history"]
    assert call_kwargs["system_prompt"] == "Keep it brief."
    assert call_kwargs["temperature"] == 0.3
    assert call_kwargs["max_output_tokens"] == 256


# ---------------------------------------------------------------------------
# Search error mapping & secret safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        (
            SearchTimeoutError("The Tavily search request timed out."),
            504,
            "search_timeout",
        ),
        (
            SearchAuthenticationError(
                "Tavily authentication failed. Check the backend TAVILY_API_KEY configuration."
            ),
            502,
            "search_authentication_error",
        ),
        (
            SearchRateLimitError(
                "Tavily rate limit or quota was exceeded. Please try again shortly."
            ),
            429,
            "search_rate_limit",
        ),
        (
            SearchConfigurationError(
                "Tavily API key is not configured. Set TAVILY_API_KEY in the backend environment."
            ),
            503,
            "search_not_configured",
        ),
    ],
)
def test_search_errors_map_to_explicit_http_responses(
    error: SearchError,
    expected_status: int,
    expected_code: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "tvly-secret-must-not-leak-99999"
    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider(error=error)
    app = create_app(
        settings=_make_settings(tavily_api_key=secret_key),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with caplog.at_level(logging.DEBUG), TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "What are the latest AI developments?"},
        )

    assert response.status_code == expected_status
    assert response.json() == {"detail": error.message, "code": expected_code}
    ai_stub.generate_mock.assert_not_awaited()
    assert secret_key not in response.text
    assert secret_key not in caplog.text


def test_missing_tavily_key_returns_503_for_search_and_200_for_direct() -> None:
    settings = _make_settings(tavily_api_key=None, search_provider="tavily")
    ai_stub = StubAIProvider()
    app = create_app(settings=settings, ai_provider=ai_stub)

    def _fail_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("No real network calls allowed in automated tests.")

    with (
        patch.object(socket, "create_connection", side_effect=_fail_network),
        TestClient(app) as client,
    ):
        direct_resp = client.post(
            "/api/chat",
            json={"message": "Explain object-oriented programming."},
        )
        search_resp = client.post(
            "/api/chat",
            json={"message": "Current ICC cricket score."},
        )

    assert direct_resp.status_code == 200
    assert search_resp.status_code == 503
    assert search_resp.json()["code"] == "search_not_configured"
    ai_stub.generate_mock.assert_awaited_once()


def test_logs_do_not_expose_query_or_search_snippets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider()
    secret_query = "Current ICC cricket score private-token-abc"
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with caplog.at_level(logging.DEBUG), TestClient(app) as client:
        response = client.post("/api/chat", json={"message": secret_query})

    assert response.status_code == 200
    assert secret_query not in caplog.text
    assert "Sensitive external snippet text." not in caplog.text
    assert "Chat routing decision" in caplog.text


def test_secret_filter_redacts_tavily_keys() -> None:
    tavily_key = "tvly-unregistered-sample-key-12345"
    record = logging.LogRecord(
        name="nexora.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Header leaked Bearer %s",
        args=(tavily_key,),
        exc_info=None,
    )
    assert _SECRET_FILTER.filter(record) is True
    assert tavily_key not in record.getMessage()
    assert "[REDACTED]" in record.getMessage()


# ---------------------------------------------------------------------------
# Invalid / inconsistent classifier output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_output",
    [
        None,
        {"needs_search": True, "category": "news"},
        ClassificationResult(needs_search=True, category=QueryCategory.DIRECT),
        ClassificationResult(needs_search=False, category=QueryCategory.NEWS),
    ],
)
def test_invalid_or_inconsistent_classifier_output_returns_masked_500(
    bad_output: object,
) -> None:
    bad_classifier = Mock(spec=QueryClassifier)
    bad_classifier.classify.return_value = bad_output

    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider()
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with (
        patch("app.services.chat.classify_query", bad_classifier.classify),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        response = client.post(
            "/api/chat",
            json={"message": "Explain object-oriented programming."},
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Internal server error.",
        "code": "internal_error",
    }
    search_stub.search_mock.assert_not_awaited()
    ai_stub.generate_mock.assert_not_awaited()


# ---------------------------------------------------------------------------
# Lifespan cleanup resilience & full offline isolation
# ---------------------------------------------------------------------------


def test_lifespan_closes_search_provider_when_ai_close_raises() -> None:
    ai_stub = StubAIProvider(close_error=RuntimeError("ai close failed"))
    search_stub = StubSearchProvider()
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with pytest.raises(RuntimeError, match="ai close failed"), TestClient(app):
        pass

    ai_stub.aclose_mock.assert_awaited_once()
    search_stub.aclose_mock.assert_awaited_once()


def test_lifespan_closes_ai_provider_when_search_close_raises() -> None:
    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider(close_error=RuntimeError("search close failed"))
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    with pytest.raises(RuntimeError, match="search close failed"), TestClient(app):
        pass

    ai_stub.aclose_mock.assert_awaited_once()
    search_stub.aclose_mock.assert_awaited_once()


def test_injected_providers_make_zero_network_calls() -> None:
    ai_stub = StubAIProvider()
    search_stub = StubSearchProvider()
    app = create_app(
        settings=_make_settings(),
        ai_provider=ai_stub,
        search_provider=search_stub,
    )

    def _fail_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("No real network calls allowed in automated tests.")

    with (
        patch.object(socket, "create_connection", side_effect=_fail_network),
        TestClient(app) as client,
    ):
        response = client.post(
            "/api/chat",
            json={"message": "What are the latest AI developments?"},
        )

    assert response.status_code == 200
    search_stub.search_mock.assert_awaited_once()
    ai_stub.generate_mock.assert_awaited_once()
