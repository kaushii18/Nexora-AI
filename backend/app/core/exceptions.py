"""Domain exceptions for AI providers and API error mapping."""

from __future__ import annotations


class AIError(Exception):
    """Base exception for all AI service failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "ai_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class AIConfigurationError(AIError):
    """Raised when an AI provider is missing required backend configuration."""

    def __init__(self, message: str, *, code: str = "ai_not_configured") -> None:
        super().__init__(message, status_code=503, code=code)


class AIBadRequestError(AIError):
    """Raised when the upstream AI provider rejects the request payload."""

    def __init__(self, message: str, *, code: str = "ai_bad_request") -> None:
        super().__init__(message, status_code=400, code=code)


class AIAuthenticationError(AIError):
    """Raised when backend credentials for the AI provider are rejected."""

    def __init__(self, message: str, *, code: str = "ai_authentication_error") -> None:
        super().__init__(message, status_code=502, code=code)


class AIRateLimitError(AIError):
    """Raised when the AI provider rate limit or quota is exceeded."""

    def __init__(self, message: str, *, code: str = "ai_rate_limit") -> None:
        super().__init__(message, status_code=429, code=code)


class AITimeoutError(AIError):
    """Raised when an AI provider call exceeds the configured timeout."""

    def __init__(self, message: str, *, code: str = "ai_timeout") -> None:
        super().__init__(message, status_code=504, code=code)


class AIResponseError(AIError):
    """Raised when the AI provider returns an empty or blocked response."""

    def __init__(self, message: str, *, code: str = "ai_invalid_response") -> None:
        super().__init__(message, status_code=502, code=code)


class AIProviderError(AIError):
    """Raised for unexpected upstream or network failures from an AI provider."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "ai_provider_error",
    ) -> None:
        super().__init__(message, status_code=status_code, code=code)
