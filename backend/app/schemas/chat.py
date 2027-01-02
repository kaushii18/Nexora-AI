"""Schemas for the /api/chat endpoint."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_MESSAGE_LENGTH = 16_000
MAX_HISTORY_MESSAGES = 50
MAX_TOTAL_HISTORY_CHARS = 200_000
MAX_SYSTEM_PROMPT_LENGTH = 4_000
MAX_OUTPUT_TOKENS_LIMIT = 8_192

ChatRole = Literal["user", "assistant"]


def _validate_clean_text(value: str, label: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{label} must not be empty or whitespace.")
    if "\x00" in stripped:
        raise ValueError(f"{label} must not contain null bytes.")
    return stripped


class ChatMessage(BaseModel):
    """A single prior message in a conversation."""

    model_config = ConfigDict(extra="forbid")

    role: ChatRole
    content: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)

    @field_validator("content")
    @classmethod
    def _validate_non_blank_content(cls, value: str) -> str:
        return _validate_clean_text(value, "Message content")


class ChatRequest(BaseModel):
    """Payload accepted by POST /api/chat."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
    )
    system_prompt: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SYSTEM_PROMPT_LENGTH,
    )
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        le=MAX_OUTPUT_TOKENS_LIMIT,
    )

    @field_validator("temperature", "max_output_tokens", mode="before")
    @classmethod
    def _reject_booleans(cls, value: Any) -> Any:
        if isinstance(value, bool):
            # Pydantic v2 only converts ValueError/AssertionError into HTTP 422 validation errors.
            raise ValueError("Boolean values are not valid for numeric parameters.")  # noqa: TRY004
        return value

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        return _validate_clean_text(value, "Message")

    @field_validator("system_prompt")
    @classmethod
    def _validate_system_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_clean_text(value, "System prompt")

    @model_validator(mode="after")
    def _validate_history_size(self) -> ChatRequest:
        total_chars = sum(len(item.content) for item in self.history)
        if total_chars > MAX_TOTAL_HISTORY_CHARS:
            raise ValueError(
                f"Conversation history exceeds the maximum total size of {MAX_TOTAL_HISTORY_CHARS} characters."
            )
        return self


class UsageMetadata(BaseModel):
    """Token usage statistics returned by an AI provider."""

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class ChatSource(BaseModel):
    """A validated web source supplied to the chat response."""

    id: str
    title: str
    url: str
    published_date: str | None = None


class ChatResponse(BaseModel):
    """Response returned by POST /api/chat."""

    reply: str
    provider: str
    model: str
    usage: UsageMetadata | None = None
    sources: list[ChatSource] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Standard error payload for AI backend failures."""

    detail: str
    code: str
