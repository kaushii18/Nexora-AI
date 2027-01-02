"""API tests for /api/health and /api/chat endpoints."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from app.core.config import Settings
from app.core.exceptions import (
    AIBadRequestError,
    AIConfigurationError,
    AIError,
    AIProviderError,
    AIRateLimitError,
    AITimeoutError,
)
from app.main import _SECRET_FILTER, create_app
from app.schemas.chat import (
    MAX_HISTORY_MESSAGES,
    MAX_MESSAGE_LENGTH,
    MAX_TOTAL_HISTORY_CHARS,
    ChatMessage,
    UsageMetadata,
)
from app.services.ai import AIProvider, ChatResult, GeminiProvider
from fastapi.testclient import TestClient
from google.genai import errors

from tests.conftest import make_fake_gemini_client


class StubAIProvider(AIProvider):
    """Configurable stub AI provider for endpoint testing."""

    def __init__(
        self,
        *,
        result: ChatResult | None = None,
        error: Exception | None = None,
        configured: bool = True,
    ) -> None:
        self._result = result
        self._error = error
        self._configured = configured
        self.generate_mock = AsyncMock(
            return_value=result
            or ChatResult(
                reply="Hello from stub!",
                provider="gemini",
                model="gemini-3.8-flash",
                usage=UsageMetadata(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            side_effect=error,
        )

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-3.8-flash"

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate_chat_response(
        self,
        message: str,
        history: Sequence[ChatMessage] = (),
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        grounding_context: str | None = None,
    ) -> ChatResult:
        return await self.generate_mock(
            message=message,
            history=list(history),
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            grounding_context=grounding_context,
        )


def test_health_endpoint_returns_non_sensitive_metadata(test_settings: Settings) -> None:
    app = create_app(settings=test_settings, ai_provider=StubAIProvider(configured=True))
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "provider": "gemini",
        "model": "gemini-3.8-flash",
        "configured": True,
    }
    assert "test-secret-api-key-value" not in response.text


def test_health_endpoint_reports_unconfigured_without_api_key() -> None:
    settings = Settings(_env_file=None, gemini_api_key=None)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["configured"] is False


def test_chat_endpoint_returns_ai_response_with_history(test_settings: Settings) -> None:
    stub = StubAIProvider()
    app = create_app(settings=test_settings, ai_provider=stub)

    payload = {
        "message": "  What did I ask before?  ",
        "history": [
            {"role": "user", "content": "My favorite color is blue."},
            {"role": "assistant", "content": "Got it, blue is your favorite color!"},
        ],
        "system_prompt": "Answer concisely.",
        "temperature": 0.4,
        "max_output_tokens": 200,
    }

    with TestClient(app) as client:
        response = client.post("/api/chat", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "reply": "Hello from stub!",
        "provider": "gemini",
        "model": "gemini-3.8-flash",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
        "sources": [],
    }

    call_kwargs = stub.generate_mock.await_args.kwargs
    assert call_kwargs["message"] == "What did I ask before?"
    assert len(call_kwargs["history"]) == 2
    assert call_kwargs["history"][0].role == "user"
    assert call_kwargs["history"][1].role == "assistant"
    assert call_kwargs["system_prompt"] == "Answer concisely."
    assert call_kwargs["temperature"] == 0.4
    assert call_kwargs["max_output_tokens"] == 200


def test_chat_endpoint_minimal_payload_defaults_history(test_settings: Settings) -> None:
    stub = StubAIProvider(
        result=ChatResult(reply="Hi there!", provider="gemini", model="gemini-3.8-flash")
    )
    app = create_app(settings=test_settings, ai_provider=stub)

    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 200
    assert response.json() == {
        "reply": "Hi there!",
        "provider": "gemini",
        "model": "gemini-3.8-flash",
        "usage": None,
        "sources": [],
    }
    assert stub.generate_mock.await_args.kwargs["history"] == []


def test_chat_endpoint_returns_503_when_api_key_missing() -> None:
    settings = Settings(_env_file=None, gemini_api_key=None)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 503
    assert response.json()["code"] == "ai_not_configured"


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        (AIBadRequestError("Bad request."), 400, "ai_bad_request"),
        (AIRateLimitError("Rate limited."), 429, "ai_rate_limit"),
        (AIProviderError("Upstream error."), 502, "ai_provider_error"),
        (AIConfigurationError("Not configured."), 503, "ai_not_configured"),
        (AITimeoutError("Timed out."), 504, "ai_timeout"),
    ],
)
def test_chat_endpoint_maps_ai_errors_to_http_statuses(
    test_settings: Settings,
    error: AIError,
    expected_status: int,
    expected_code: str,
) -> None:
    app = create_app(settings=test_settings, ai_provider=StubAIProvider(error=error))
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == expected_status
    assert response.json() == {"detail": error.message, "code": expected_code}


def test_chat_endpoint_masks_unexpected_exception(test_settings: Settings) -> None:
    stub = StubAIProvider(error=RuntimeError("sensitive internal detail"))
    app = create_app(settings=test_settings, ai_provider=stub)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error.", "code": "internal_error"}
    assert "sensitive internal detail" not in response.text


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {},
        {"message": ""},
        {"message": "   \n  "},
        {"message": "a" * (MAX_MESSAGE_LENGTH + 1)},
        {"message": "Hi", "history": [{"role": "system", "content": "nope"}]},
        {"message": "Hi", "history": [{"role": "model", "content": "wrong role"}]},
        {"message": "Hi", "history": [{"role": "user", "content": "   "}]},
        {
            "message": "Hi",
            "history": [
                {"role": "user", "content": f"msg {i}"}
                for i in range(MAX_HISTORY_MESSAGES + 1)
            ],
        },
        {"message": "Hi", "temperature": -0.1},
        {"message": "Hi", "temperature": 2.5},
        {"message": "Hi", "temperature": True},
        {"message": "Hi", "temperature": False},
        {"message": "Hi", "max_output_tokens": 0},
        {"message": "Hi", "max_output_tokens": True},
        {"message": "Hi\x00there"},
        {"message": "Hi", "history": [{"role": "user", "content": "bad\x00msg"}]},
        {"message": "Hi", "system_prompt": "sys\x00prompt"},
        {
            "message": "Hi",
            "history": [
                {"role": "user", "content": "x" * 15_000}
                for _ in range((MAX_TOTAL_HISTORY_CHARS // 15_000) + 1)
            ],
        },
        {"message": "Hi", "system_prompt": "   "},
        {"message": "Hi", "unexpected_field": True},
    ],
)
def test_chat_endpoint_validation_errors(
    test_settings: Settings,
    invalid_payload: dict[str, object],
) -> None:
    stub = StubAIProvider()
    app = create_app(settings=test_settings, ai_provider=stub)

    with TestClient(app) as client:
        response = client.post("/api/chat", json=invalid_payload)

    assert response.status_code == 422
    stub.generate_mock.assert_not_awaited()


def test_chat_endpoint_does_not_leak_api_key_on_auth_failure(
    test_settings: Settings,
) -> None:
    secret_key = "top-secret-gemini-key"
    api_error = errors.APIError(
        401,
        {"error": {"message": f"Invalid key {secret_key}", "status": "UNAUTHENTICATED"}},
    )
    fake_client = make_fake_gemini_client(side_effect=api_error)
    provider = GeminiProvider(
        api_key=secret_key,
        model="gemini-3.8-flash",
        client=fake_client,
    )
    app = create_app(settings=test_settings, ai_provider=provider)

    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 502
    assert response.json()["code"] == "ai_authentication_error"
    assert secret_key not in response.text


def test_chat_endpoint_with_mocked_gemini_sdk_end_to_end(
    test_settings: Settings,
) -> None:
    fake_response = SimpleNamespace(
        text="End-to-end mocked reply.",
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=7,
            candidates_token_count=3,
            total_token_count=10,
        ),
    )
    fake_client = make_fake_gemini_client(response=fake_response)
    provider = GeminiProvider(
        api_key="test-key",
        model="gemini-3.8-flash",
        client=fake_client,
    )
    app = create_app(settings=test_settings, ai_provider=provider)

    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={
                "message": "Summarize Nexora AI",
                "history": [{"role": "user", "content": "Hi"}],
            },
        )

    assert response.status_code == 200
    assert response.json()["reply"] == "End-to-end mocked reply."
    assert response.json()["provider"] == "gemini"
    assert response.json()["model"] == "gemini-3.8-flash"
    assert response.json()["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
    }


def test_secret_redacting_log_filter_masks_keys() -> None:
    import logging

    secret = "my-custom-backend-secret-12345"
    _SECRET_FILTER.register_secret(secret)

    record = logging.LogRecord(
        name="nexora.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Failed calling https://example.com?key=%s with %s and AIzaSyDummyKeyValue999999",
        args=(secret, "AIzaSyAnotherFakeKey12345"),
        exc_info=None,
    )
    assert _SECRET_FILTER.filter(record) is True
    rendered = record.getMessage()
    assert secret not in rendered
    assert "AIzaSyDummyKeyValue999999" not in rendered
    assert "AIzaSyAnotherFakeKey12345" not in rendered
    assert "[REDACTED]" in rendered
