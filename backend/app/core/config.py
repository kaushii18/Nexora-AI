"""Application configuration loaded from backend environment variables."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent

DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_SYSTEM_PROMPT = (
    "You are Nexora AI, a helpful, accurate, and concise assistant."
)


class Settings(BaseSettings):
    """Runtime settings for the Nexora AI backend."""

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Nexora AI"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    ai_provider: str = "gemini"
    ai_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    search_provider: str = "tavily"
    search_max_results: int = Field(default=5, ge=1, le=50)
    search_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)

    gemini_api_key: SecretStr | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_system_prompt: str | None = DEFAULT_SYSTEM_PROMPT
    gemini_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    gemini_max_output_tokens: int | None = Field(default=None, ge=1, le=8192)

    tavily_api_key: SecretStr | None = None

    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_ALLOWED_ORIGINS)
    )

    @field_validator("ai_provider", "search_provider", "gemini_model", mode="before")
    @classmethod
    def _strip_required_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("gemini_model")
    @classmethod
    def _validate_gemini_model(cls, value: str) -> str:
        if not value:
            raise ValueError("GEMINI_MODEL must not be empty.")
        return value

    @field_validator("ai_provider")
    @classmethod
    def _validate_ai_provider(cls, value: str) -> str:
        normalized = value.lower()
        if not normalized:
            raise ValueError("AI_PROVIDER must not be empty.")
        return normalized

    @field_validator("search_provider")
    @classmethod
    def _validate_search_provider(cls, value: str) -> str:
        normalized = value.lower()
        if not normalized:
            raise ValueError("SEARCH_PROVIDER must not be empty.")
        return normalized

    @field_validator("search_max_results", mode="before")
    @classmethod
    def _reject_bool_search_max_results(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("SEARCH_MAX_RESULTS must be a positive integer.")  # noqa: TRY004
        return value

    @field_validator("gemini_api_key", "tavily_api_key", mode="before")
    @classmethod
    def _normalize_api_key(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("gemini_system_prompt", mode="before")
    @classmethod
    def _normalize_optional_prompt(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("gemini_temperature", "gemini_max_output_tokens", mode="before")
    @classmethod
    def _normalize_blank_numeric(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _parse_allowed_origins(cls, value: Any) -> list[str]:
        if value is None:
            return list(DEFAULT_ALLOWED_ORIGINS)
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "ALLOWED_ORIGINS JSON value is invalid."
                    ) from exc
                if not isinstance(parsed, list) or not all(
                    isinstance(item, str) for item in parsed
                ):
                    raise ValueError(
                        "ALLOWED_ORIGINS JSON value must be a list of strings."
                    )
                return [item.strip() for item in parsed if item.strip()]
            return [item.strip() for item in raw.split(",") if item.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        raise ValueError("ALLOWED_ORIGINS must be a comma-separated string or list.")

    def get_gemini_api_key(self) -> str | None:
        """Return the plain Gemini API key for backend SDK use only."""
        if self.gemini_api_key is None:
            return None
        secret = self.gemini_api_key.get_secret_value().strip()
        return secret or None

    def get_tavily_api_key(self) -> str | None:
        """Return the plain Tavily API key for backend HTTP requests only."""
        if self.tavily_api_key is None:
            return None
        secret = self.tavily_api_key.get_secret_value().strip()
        return secret or None


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings loaded from environment variables."""
    return Settings()
