"""Schemas for the /api/chat endpoint."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_MESSAGE_LENGTH = 16_000
MAX_HISTORY_MESSAGES = 50
MAX_SYSTEM_PROMPT_LENGTH = 4_000
MAX_OUTPUT_TOKENS_LIMIT = 8_192

ChatRole = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    """A single prior message in a conversation."""

    model_config = ConfigDict(extra="forbid")

    role: ChatRole
    content: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)

    @field_validator("content")
    @classmethod
    def _validate_non_blank_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Message content must not be empty or whitespace.")
        return stripped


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
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        le=MAX_OUTPUT_TOKENS_LIMIT,
    )

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Message must not be empty or whitespace.")
        return stripped

    @field_validator("system_prompt")
    @classmethod
    def _validate_system_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("System prompt must not be empty or whitespace.")
        return stripped


class UsageMetadata(BaseModel):
    """Token usage statistics returned by an AI provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ChatResponse(BaseModel):
    """Response returned by POST /api/chat."""

    reply: str
    provider: str
    model: str
    usage: UsageMetadata | None = None


class ErrorResponse(BaseModel):
    """Standard error payload for AI backend failures."""

    detail: str
    code: str
