"""Shared fixtures for backend unit and API tests."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings


@pytest.fixture
def test_settings() -> Settings:
    """Return isolated settings that ignore local .env files."""
    return Settings(
        _env_file=None,
        app_env="test",
        ai_provider="gemini",
        gemini_api_key="test-secret-api-key-value",
        gemini_model="gemini-3.8-flash",
        gemini_system_prompt="You are a test assistant.",
        ai_timeout_seconds=5.0,
    )


def make_fake_gemini_client(
    *,
    response: SimpleNamespace | None = None,
    side_effect: BaseException | None = None,
) -> SimpleNamespace:
    """Build a lightweight fake matching google.genai.Client async surface."""
    generate_content = AsyncMock(return_value=response, side_effect=side_effect)
    aclose = AsyncMock()
    return SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content),
            aclose=aclose,
        )
    )
