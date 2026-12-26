"""Unit tests for the modular AI provider service and GeminiProvider."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import patch

import httpx2
import pytest
from google.genai import errors

from app.core.config import Settings
from app.core.exceptions import (
    AIAuthenticationError,
    AIBadRequestError,
    AIConfigurationError,
    AIProviderError,
    AIRateLimitError,
    AIResponseError,
    AITimeoutError,
)
from app.schemas.chat import ChatMessage
from app.services.ai import (
    AIProvider,
    ChatResult,
    GeminiProvider,
    create_ai_provider,
    list_registered_providers,
)
from app.services.ai import factory as ai_factory
from tests.conftest import make_fake_gemini_client


def test_gemini_provider_maps_history_and_extracts_usage() -> None:
    response = SimpleNamespace(
        text="  Hello back!  ",
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=11,
            candidates_token_count=4,
            total_token_count=15,
        ),
    )
    fake_client = make_fake_gemini_client(response=response)
    provider = GeminiProvider(
        api_key="super-secret",
        model="gemini-3.8-flash",
        timeout_seconds=10.0,
        default_system_prompt="Be concise.",
        default_temperature=0.3,
        default_max_output_tokens=256,
        client=fake_client,
    )

    history = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hello!"),
    ]
    result = asyncio.run(provider.generate_chat_response("How are you?", history))

    assert result.reply == "Hello back!"
    assert result.provider == "gemini"
    assert result.model == "gemini-3.8-flash"
    assert result.usage is not None
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 4
    assert result.usage.total_tokens == 15

    kwargs = fake_client.aio.models.generate_content.await_args.kwargs
    assert kwargs["model"] == "gemini-3.8-flash"
    assert [item.role for item in kwargs["contents"]] == ["user", "model", "user"]
    assert [item.parts[0].text for item in kwargs["contents"]] == [
        "Hi",
        "Hello!",
        "How are you?",
    ]
    assert kwargs["config"].system_instruction == "Be concise."
    assert kwargs["config"].temperature == 0.3
    assert kwargs["config"].max_output_tokens == 256


def test_gemini_provider_uses_request_overrides_over_defaults() -> None:
    response = SimpleNamespace(
        text="Override reply",
        prompt_feedback=None,
        candidates=[],
        usage_metadata=None,
    )
    fake_client = make_fake_gemini_client(response=response)
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        default_system_prompt="Default prompt",
        default_temperature=0.2,
        default_max_output_tokens=100,
        client=fake_client,
    )

    result = asyncio.run(
        provider.generate_chat_response(
            "Ping",
            system_prompt="Custom prompt",
            temperature=0.9,
            max_output_tokens=512,
        )
    )

    assert result.usage is None
    config = fake_client.aio.models.generate_content.await_args.kwargs["config"]
    assert config.system_instruction == "Custom prompt"
    assert config.temperature == 0.9
    assert config.max_output_tokens == 512


def test_gemini_provider_omits_config_when_no_optional_fields_set() -> None:
    response = SimpleNamespace(
        text="Plain reply",
        prompt_feedback=None,
        candidates=[],
        usage_metadata=None,
    )
    fake_client = make_fake_gemini_client(response=response)
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    asyncio.run(provider.generate_chat_response("Hello"))
    kwargs = fake_client.aio.models.generate_content.await_args.kwargs
    assert kwargs["config"] is None


def test_gemini_provider_missing_api_key_raises_configuration_error() -> None:
    provider = GeminiProvider(api_key=None, model="gemini-3.8-flash")
    assert provider.is_configured is False

    with pytest.raises(AIConfigurationError) as exc_info:
        asyncio.run(provider.generate_chat_response("Hello"))

    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "ai_not_configured"


def test_gemini_provider_validates_constructor_inputs() -> None:
    with pytest.raises(AIConfigurationError):
        GeminiProvider(api_key="key", model="   ")

    with pytest.raises(AIConfigurationError):
        GeminiProvider(api_key="key", model="gemini-3.8-flash", timeout_seconds=0)


def test_gemini_provider_rejects_blank_message() -> None:
    fake_client = make_fake_gemini_client()
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(AIBadRequestError):
        asyncio.run(provider.generate_chat_response("   \n\t  "))

    fake_client.aio.models.generate_content.assert_not_awaited()


def test_gemini_provider_initializes_sdk_client_with_timeout_and_no_retries() -> None:
    response = SimpleNamespace(
        text="SDK reply",
        prompt_feedback=None,
        candidates=[],
        usage_metadata=None,
    )
    fake_client = make_fake_gemini_client(response=response)
    provider = GeminiProvider(
        api_key="sdk-secret-key",
        model="gemini-3.8-flash",
        timeout_seconds=12.5,
    )

    with patch("app.services.ai.gemini.genai.Client", return_value=fake_client) as mock_cls:
        result = asyncio.run(provider.generate_chat_response("Hello"))
        asyncio.run(provider.aclose())

    assert result.reply == "SDK reply"
    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args.kwargs
    assert call_kwargs["api_key"] == "sdk-secret-key"
    assert call_kwargs["http_options"].timeout == 12_500
    assert call_kwargs["http_options"].retry_options.attempts == 1
    fake_client.aio.aclose.assert_awaited_once()


def test_gemini_provider_aclose_does_not_close_injected_client() -> None:
    fake_client = make_fake_gemini_client()
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    asyncio.run(provider.aclose())
    fake_client.aio.aclose.assert_not_awaited()


def test_gemini_provider_timeout_from_asyncio_wait_for() -> None:
    async def slow_call(**_kwargs: object) -> None:
        await asyncio.sleep(0.2)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=slow_call),
        )
    )
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        timeout_seconds=0.02,
        client=fake_client,
    )

    with pytest.raises(AITimeoutError) as exc_info:
        asyncio.run(provider.generate_chat_response("Hello"))

    assert exc_info.value.status_code == 504
    assert exc_info.value.code == "ai_timeout"


def test_gemini_provider_timeout_from_httpx2() -> None:
    fake_client = make_fake_gemini_client(
        side_effect=httpx2.ReadTimeout("Timed out reading response")
    )
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(AITimeoutError) as exc_info:
        asyncio.run(provider.generate_chat_response("Hello"))

    assert exc_info.value.status_code == 504


@pytest.mark.parametrize(
    ("status_code", "expected_exc", "expected_http_status", "expected_code"),
    [
        (429, AIRateLimitError, 429, "ai_rate_limit"),
        (401, AIAuthenticationError, 502, "ai_authentication_error"),
        (403, AIAuthenticationError, 502, "ai_authentication_error"),
        (404, AIProviderError, 502, "ai_model_not_found"),
        (400, AIBadRequestError, 400, "ai_bad_request"),
        (408, AITimeoutError, 504, "ai_timeout"),
        (504, AITimeoutError, 504, "ai_timeout"),
        (503, AIProviderError, 503, "ai_unavailable"),
        (500, AIProviderError, 502, "ai_upstream_error"),
    ],
)
def test_gemini_provider_maps_api_errors(
    status_code: int,
    expected_exc: type[Exception],
    expected_http_status: int,
    expected_code: str,
) -> None:
    secret_key = "ultra-secret-do-not-leak"
    api_error = errors.APIError(
        status_code,
        {"error": {"message": f"upstream failed ({secret_key})", "status": "ERROR"}},
    )
    fake_client = make_fake_gemini_client(side_effect=api_error)
    provider = GeminiProvider(
        api_key=secret_key,
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(expected_exc) as exc_info:
        asyncio.run(provider.generate_chat_response("Hello"))

    assert exc_info.value.status_code == expected_http_status
    assert exc_info.value.code == expected_code
    assert secret_key not in exc_info.value.message


def test_gemini_provider_connection_error() -> None:
    fake_client = make_fake_gemini_client(
        side_effect=httpx2.ConnectError("DNS lookup failed")
    )
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(AIProviderError) as exc_info:
        asyncio.run(provider.generate_chat_response("Hello"))

    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "ai_connection_error"


def test_gemini_provider_blocked_prompt_raises_response_error() -> None:
    blocked_reason = SimpleNamespace(value="SAFETY")
    response = SimpleNamespace(
        text=None,
        prompt_feedback=SimpleNamespace(block_reason=blocked_reason),
        candidates=[],
        usage_metadata=None,
    )
    fake_client = make_fake_gemini_client(response=response)
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(AIResponseError) as exc_info:
        asyncio.run(provider.generate_chat_response("Blocked input"))

    assert "SAFETY" in exc_info.value.message


def test_gemini_provider_empty_response_with_finish_reason() -> None:
    response = SimpleNamespace(
        text="   ",
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value="MAX_TOKENS"))],
        usage_metadata=None,
    )
    fake_client = make_fake_gemini_client(response=response)
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(AIResponseError) as exc_info:
        asyncio.run(provider.generate_chat_response("Hello"))

    assert "MAX_TOKENS" in exc_info.value.message


def test_gemini_provider_empty_response_without_candidates() -> None:
    response = SimpleNamespace(
        text=None,
        prompt_feedback=None,
        candidates=[],
        usage_metadata=None,
    )
    fake_client = make_fake_gemini_client(response=response)
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(AIResponseError) as exc_info:
        asyncio.run(provider.generate_chat_response("Hello"))

    assert exc_info.value.code == "ai_invalid_response"


def test_provider_factory_registers_and_resolves_custom_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyProvider(AIProvider):
        @property
        def provider_name(self) -> str:
            return "dummy"

        @property
        def model_name(self) -> str:
            return "dummy-v1"

        async def generate_chat_response(
            self,
            message: str,
            history: Sequence[ChatMessage] = (),
            *,
            system_prompt: str | None = None,
            temperature: float | None = None,
            max_output_tokens: int | None = None,
        ) -> ChatResult:
            return ChatResult(
                reply=f"echo:{message}",
                provider=self.provider_name,
                model=self.model_name,
            )

    monkeypatch.setitem(ai_factory._PROVIDER_REGISTRY, "dummy", lambda _s: DummyProvider())
    assert "gemini" in list_registered_providers()
    assert "dummy" in list_registered_providers()

    settings = Settings(_env_file=None, ai_provider="dummy")
    provider = create_ai_provider(settings)
    assert isinstance(provider, DummyProvider)

    result = asyncio.run(provider.generate_chat_response("hi"))
    assert result.reply == "echo:hi"


def test_provider_factory_rejects_unknown_provider() -> None:
    settings = Settings(_env_file=None, ai_provider="unknown-provider")
    with pytest.raises(AIConfigurationError) as exc_info:
        create_ai_provider(settings)

    assert exc_info.value.code == "unsupported_ai_provider"
    assert "gemini" in exc_info.value.message


def test_settings_handles_blank_env_values_and_secret_masking() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="   ",
        gemini_system_prompt="  ",
        gemini_temperature="",
        gemini_max_output_tokens=" ",
        allowed_origins="http://localhost:3000, http://127.0.0.1:5173",
    )

    assert settings.get_gemini_api_key() is None
    assert settings.gemini_system_prompt is None
    assert settings.gemini_temperature is None
    assert settings.gemini_max_output_tokens is None
    assert settings.allowed_origins == [
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    secret_settings = Settings(_env_file=None, gemini_api_key="AIza-secret-value")
    assert "AIza-secret-value" not in repr(secret_settings)
    assert secret_settings.get_gemini_api_key() == "AIza-secret-value"


def test_gemini_provider_handles_malformed_sdk_responses() -> None:
    class RaisingTextResponse:
        prompt_feedback = None
        candidates = ()
        usage_metadata = None

        @property
        def text(self) -> str:
            raise ValueError("Cannot convert non-text part to text")

    for bad_response in (
        None,
        RaisingTextResponse(),
        SimpleNamespace(text=None, prompt_feedback=None, candidates="not-a-list", usage_metadata=None),
        SimpleNamespace(text=None, prompt_feedback=None, candidates=[None], usage_metadata=None),
    ):
        provider = GeminiProvider(
            api_key="key",
            model="gemini-3.8-flash",
            client=make_fake_gemini_client(response=bad_response),
        )
        with pytest.raises(AIResponseError) as exc_info:
            asyncio.run(provider.generate_chat_response("Hello"))
        assert exc_info.value.status_code == 502
        assert exc_info.value.code == "ai_invalid_response"


def test_gemini_provider_ignores_malformed_usage_metadata() -> None:
    response = SimpleNamespace(
        text="Valid reply",
        prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=True,
            candidates_token_count=-5,
            total_token_count="not-an-int",
        ),
    )
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=make_fake_gemini_client(response=response),
    )

    result = asyncio.run(provider.generate_chat_response("Hello"))
    assert result.reply == "Valid reply"
    assert result.usage is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": float("nan")},
        {"default_temperature": -0.5},
        {"default_temperature": 2.5},
        {"default_temperature": True},
        {"default_max_output_tokens": 0},
        {"default_max_output_tokens": 8193},
        {"default_max_output_tokens": False},
    ],
)
def test_gemini_provider_rejects_invalid_numeric_defaults(kwargs: dict[str, object]) -> None:
    with pytest.raises(AIConfigurationError):
        GeminiProvider(api_key="key", model="gemini-3.8-flash", **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "call_kwargs",
    [
        {"temperature": float("nan")},
        {"temperature": 2.5},
        {"temperature": False},
        {"max_output_tokens": 0},
        {"max_output_tokens": 8193},
        {"max_output_tokens": True},
    ],
)
def test_gemini_provider_enforces_request_parameter_bounds(
    call_kwargs: dict[str, object],
) -> None:
    fake_client = make_fake_gemini_client()
    provider = GeminiProvider(
        api_key="key",
        model="gemini-3.8-flash",
        client=fake_client,
    )

    with pytest.raises(AIBadRequestError):
        asyncio.run(provider.generate_chat_response("Hello", **call_kwargs))  # type: ignore[arg-type]

    fake_client.aio.models.generate_content.assert_not_awaited()


def test_gemini_provider_aclose_clears_client_even_on_error() -> None:
    fake_client = make_fake_gemini_client(
        response=SimpleNamespace(
            text="ok",
            prompt_feedback=None,
            candidates=[],
            usage_metadata=None,
        )
    )
    fake_client.aio.aclose.side_effect = RuntimeError("close failed")
    provider = GeminiProvider(api_key="key", model="gemini-3.8-flash")

    with patch("app.services.ai.gemini.genai.Client", return_value=fake_client):
        asyncio.run(provider.generate_chat_response("Hello"))

    with pytest.raises(RuntimeError, match="close failed"):
        asyncio.run(provider.aclose())
    assert provider._client is None


def test_settings_rejects_malformed_allowed_origins_json() -> None:
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS JSON value is invalid"):
        Settings(_env_file=None, allowed_origins="[http://localhost:3000")
