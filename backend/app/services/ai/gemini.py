"""Google Gemini AI provider using the official google-genai Python SDK."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from typing import Any

import httpx
import httpx2
from google import genai
from google.genai import errors, types

from app.core.exceptions import (
    AIAuthenticationError,
    AIBadRequestError,
    AIConfigurationError,
    AIProviderError,
    AIRateLimitError,
    AIResponseError,
    AITimeoutError,
)
from app.schemas.chat import MAX_OUTPUT_TOKENS_LIMIT, ChatMessage, UsageMetadata
from app.services.ai.base import AIProvider, ChatResult

logger = logging.getLogger(__name__)


def _format_enum_value(value: Any) -> str:
    if value is None:
        return "unknown"
    enum_val = getattr(value, "value", None)
    if enum_val is not None:
        return str(enum_val)
    return str(value)


def _build_contents(
    message: str,
    history: Sequence[ChatMessage],
) -> list[types.Content]:
    contents: list[types.Content] = [
        types.Content(
            role="model" if item.role == "assistant" else "user",
            parts=[types.Part.from_text(text=item.content)],
        )
        for item in history
    ]
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)],
        )
    )
    return contents


def _safe_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _extract_usage(response: Any) -> UsageMetadata | None:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    prompt_tokens = _safe_non_negative_int(getattr(usage, "prompt_token_count", None))
    completion_tokens = _safe_non_negative_int(
        getattr(usage, "candidates_token_count", None)
    )
    total_tokens = _safe_non_negative_int(getattr(usage, "total_token_count", None))
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None
    return UsageMetadata(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _extract_reply_text(response: Any) -> str:
    if response is None:
        raise AIResponseError("The AI provider returned an empty response.")

    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None)

    try:
        text = getattr(response, "text", None)
    except (ValueError, AttributeError, TypeError):
        text = None

    if isinstance(text, str) and text.strip():
        return text.strip()

    if block_reason is not None:
        reason = _format_enum_value(block_reason)
        raise AIResponseError(f"The prompt was blocked by the AI provider ({reason}).")

    candidates = getattr(response, "candidates", None)
    if isinstance(candidates, (list, tuple)) and candidates:
        first_candidate = candidates[0]
        finish_reason = (
            getattr(first_candidate, "finish_reason", None)
            if first_candidate is not None
            else None
        )
        if finish_reason is not None:
            reason = _format_enum_value(finish_reason)
            raise AIResponseError(
                f"The AI provider returned an empty response (finish reason: {reason})."
            )

    raise AIResponseError("The AI provider returned an empty response.")


class GeminiProvider(AIProvider):
    """AIProvider implementation backed by Google's official google-genai SDK."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        timeout_seconds: float = 30.0,
        default_system_prompt: str | None = None,
        default_temperature: float | None = None,
        default_max_output_tokens: int | None = None,
        client: Any | None = None,
    ) -> None:
        normalized_model = model.strip()
        if not normalized_model:
            raise AIConfigurationError(
                "GEMINI_MODEL must be set to a valid Gemini model name."
            )
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise AIConfigurationError(
                "AI_TIMEOUT_SECONDS must be a finite number greater than zero."
            )
        if default_temperature is not None and (
            isinstance(default_temperature, bool)
            or not math.isfinite(default_temperature)
            or not (0.0 <= default_temperature <= 2.0)
        ):
            raise AIConfigurationError(
                "GEMINI_TEMPERATURE must be a finite number between 0.0 and 2.0."
            )
        if default_max_output_tokens is not None and (
            isinstance(default_max_output_tokens, bool)
            or not isinstance(default_max_output_tokens, int)
            or not (1 <= default_max_output_tokens <= MAX_OUTPUT_TOKENS_LIMIT)
        ):
            raise AIConfigurationError(
                f"GEMINI_MAX_OUTPUT_TOKENS must be an integer between 1 and {MAX_OUTPUT_TOKENS_LIMIT}."
            )

        self._api_key = api_key.strip() if api_key else None
        self._model = normalized_model
        self._timeout_seconds = timeout_seconds
        self._default_system_prompt = (
            default_system_prompt.strip() if default_system_prompt else None
        )
        self._default_temperature = default_temperature
        self._default_max_output_tokens = default_max_output_tokens
        self._client = client
        self._owns_client = client is None

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_configured(self) -> bool:
        return self._client is not None or bool(self._api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise AIConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the backend environment."
            )
        timeout_ms = max(1, round(self._timeout_seconds * 1000))
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._owns_client = True
        return self._client

    def _build_config(
        self,
        *,
        system_prompt: str | None,
        temperature: float | None,
        max_output_tokens: int | None,
    ) -> types.GenerateContentConfig | None:
        config_kwargs: dict[str, Any] = {}

        effective_prompt = (
            system_prompt.strip()
            if system_prompt is not None and system_prompt.strip()
            else self._default_system_prompt
        )
        if effective_prompt:
            config_kwargs["system_instruction"] = effective_prompt

        effective_temp = (
            temperature if temperature is not None else self._default_temperature
        )
        if effective_temp is not None:
            if (
                isinstance(effective_temp, bool)
                or not math.isfinite(effective_temp)
                or not (0.0 <= effective_temp <= 2.0)
            ):
                raise AIBadRequestError(
                    "Temperature must be a finite number between 0.0 and 2.0."
                )
            config_kwargs["temperature"] = effective_temp

        effective_max_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else self._default_max_output_tokens
        )
        if effective_max_tokens is not None:
            if (
                isinstance(effective_max_tokens, bool)
                or not isinstance(effective_max_tokens, int)
                or not (1 <= effective_max_tokens <= MAX_OUTPUT_TOKENS_LIMIT)
            ):
                raise AIBadRequestError(
                    f"max_output_tokens must be an integer between 1 and {MAX_OUTPUT_TOKENS_LIMIT}."
                )
            config_kwargs["max_output_tokens"] = effective_max_tokens

        if not config_kwargs:
            return None
        return types.GenerateContentConfig(**config_kwargs)

    def _map_api_error(self, exc: errors.APIError) -> AIProviderError | AIResponseError:
        code = exc.code
        status = getattr(exc, "status", None)
        logger.warning(
            "Gemini API error (code=%s, status=%s, model=%s)",
            code,
            status,
            self._model,
        )

        if code == 429:
            return AIRateLimitError(
                "The AI provider rate limit or quota was exceeded. Please try again shortly."
            )
        if code in (401, 403):
            return AIAuthenticationError(
                "AI provider authentication failed. Check the backend GEMINI_API_KEY configuration."
            )
        if code == 404:
            return AIProviderError(
                f"Configured Gemini model '{self._model}' was not found or is unavailable.",
                status_code=502,
                code="ai_model_not_found",
            )
        if code == 400:
            return AIBadRequestError(
                "The AI provider rejected the request parameters."
            )
        if code in (408, 504):
            return AITimeoutError(
                "The AI provider timed out while generating a response."
            )
        if code == 503:
            return AIProviderError(
                "The AI provider is temporarily unavailable. Please try again shortly.",
                status_code=503,
                code="ai_unavailable",
            )
        return AIProviderError(
            "The AI provider encountered an upstream error.",
            status_code=502,
            code="ai_upstream_error",
        )

    async def generate_chat_response(
        self,
        message: str,
        history: Sequence[ChatMessage] = (),
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> ChatResult:
        cleaned_message = message.strip()
        if not cleaned_message:
            raise AIBadRequestError("Message must not be empty or whitespace.")

        client = self._get_client()
        contents = _build_contents(cleaned_message, history)
        config = self._build_config(
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                ),
                timeout=self._timeout_seconds,
            )
        except (TimeoutError, httpx.TimeoutException, httpx2.TimeoutException) as exc:
            logger.warning(
                "Gemini request timed out after %.2fs (model=%s)",
                self._timeout_seconds,
                self._model,
            )
            raise AITimeoutError(
                "The AI provider timed out while generating a response."
            ) from exc
        except errors.APIError as exc:
            raise self._map_api_error(exc) from exc
        except (httpx.RequestError, httpx2.RequestError, OSError) as exc:
            logger.warning(
                "Gemini connection error (%s, model=%s)",
                type(exc).__name__,
                self._model,
            )
            raise AIProviderError(
                "Unable to reach the AI provider.",
                status_code=502,
                code="ai_connection_error",
            ) from exc

        reply = _extract_reply_text(response)
        usage = _extract_usage(response)
        return ChatResult(
            reply=reply,
            provider=self.provider_name,
            model=self._model,
            usage=usage,
        )

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            client = self._client
            self._client = None
            aio_client = getattr(client, "aio", None)
            aclose_fn = getattr(aio_client, "aclose", None)
            if aclose_fn is not None:
                await aclose_fn()
