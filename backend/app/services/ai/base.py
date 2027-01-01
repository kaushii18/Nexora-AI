"""Abstract interface for pluggable AI chat providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from app.schemas.chat import ChatMessage, UsageMetadata


@dataclass(frozen=True, slots=True)
class ChatResult:
    """Normalized response returned by any AIProvider implementation."""

    reply: str
    provider: str
    model: str
    usage: UsageMetadata | None = None


class AIProvider(ABC):
    """Base contract for AI chat providers (Gemini, OpenAI, Anthropic, etc.)."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier for this provider (e.g. 'gemini')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier."""

    @property
    def is_configured(self) -> bool:
        """Whether required credentials/configuration are present."""
        return True

    @abstractmethod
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
        """Generate a reply for the user message given prior conversation history."""

    async def aclose(self) -> None:
        """Release any underlying async client resources."""
        return
