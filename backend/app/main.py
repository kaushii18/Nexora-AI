"""FastAPI application entrypoint for the Nexora AI backend."""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import chat, health
from app.core.config import REPO_ROOT, Settings, get_settings
from app.core.exceptions import AIError
from app.services.ai import AIProvider, create_ai_provider
from app.services.search import SearchError, SearchProvider, create_search_provider

logger = logging.getLogger(__name__)
FRONTEND_DIR = REPO_ROOT / "frontend"


_API_KEY_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z_\-]{12,}|tvly-[0-9A-Za-z_\-]{8,}|([?&]key=)[^&\s\"']+)",
    re.IGNORECASE,
)


class _SecretRedactingFilter(logging.Filter):
    """Redact known API keys and key query parameters from log records."""

    def __init__(self) -> None:
        super().__init__()
        self._secrets: set[str] = set()

    def register_secret(self, secret: str | None) -> None:
        if secret and len(secret) >= 8:
            self._secrets.add(secret)

    def _redact(self, text: str) -> str:
        redacted = text
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        if _API_KEY_PATTERN.search(redacted):
            redacted = _API_KEY_PATTERN.sub(
                lambda m: f"{m.group(2)}[REDACTED]" if m.group(2) else "[REDACTED]",
                redacted,
            )
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except (TypeError, ValueError):
            rendered = str(record.msg)
        redacted = self._redact(rendered)
        if redacted != rendered:
            record.msg = redacted
            record.args = ()
        if record.exc_info and record.exc_text is None:
            formatter = logging.Formatter()
            exc_text = formatter.formatException(record.exc_info)
            redacted_exc = self._redact(exc_text)
            if redacted_exc != exc_text:
                record.exc_text = redacted_exc
                record.exc_info = None
        return True


_SECRET_FILTER = _SecretRedactingFilter()


def _configure_logging(
    level: str,
    *,
    secret: str | None = None,
    secrets: Sequence[str | None] = (),
) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _SECRET_FILTER.register_secret(secret)
    for item in secrets:
        _SECRET_FILTER.register_secret(item)
    root_logger = logging.getLogger()
    if _SECRET_FILTER not in root_logger.filters:
        root_logger.addFilter(_SECRET_FILTER)
    for handler in root_logger.handlers:
        if _SECRET_FILTER not in handler.filters:
            handler.addFilter(_SECRET_FILTER)


def create_app(
    *,
    settings: Settings | None = None,
    ai_provider: AIProvider | None = None,
    search_provider: SearchProvider | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    _configure_logging(
        resolved_settings.app_log_level,
        secret=resolved_settings.get_gemini_api_key(),
        secrets=(resolved_settings.get_tavily_api_key(),),
    )

    resolved_provider = (
        ai_provider
        if ai_provider is not None
        else create_ai_provider(resolved_settings)
    )
    resolved_search_provider = (
        search_provider
        if search_provider is not None
        else create_search_provider(
            resolved_settings.search_provider,
            settings=resolved_settings,
        )
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s (env=%s, provider=%s, model=%s, configured=%s, "
            "search_provider=%s, search_configured=%s)",
            resolved_settings.app_name,
            resolved_settings.app_env,
            resolved_provider.provider_name,
            resolved_provider.model_name,
            resolved_provider.is_configured,
            resolved_search_provider.provider_name,
            resolved_search_provider.is_configured,
        )
        try:
            yield
        finally:
            cleanup_error: BaseException | None = None
            for attr_name in ("ai_provider", "search_provider"):
                provider = getattr(app_instance.state, attr_name, None)
                if provider is None:
                    continue
                try:
                    await provider.aclose()
                except Exception as exc:  # noqa: BLE001 — always attempt closing all providers during shutdown
                    logger.warning(
                        "Error closing %s (%s)",
                        attr_name,
                        type(exc).__name__,
                    )
                    if cleanup_error is None:
                        cleanup_error = exc
            if cleanup_error is not None:
                raise cleanup_error

    application = FastAPI(
        title=f"{resolved_settings.app_name} API",
        version="0.1.0",
        description="Backend intelligence API for Nexora AI.",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.ai_provider = resolved_provider
    application.state.search_provider = resolved_search_provider

    if resolved_settings.allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization"],
        )

    @application.exception_handler(AIError)
    async def handle_ai_error(_request: Request, exc: AIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
        )

    @application.exception_handler(SearchError)
    async def handle_search_error(_request: Request, exc: SearchError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled backend error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "code": "internal_error"},
        )

    application.include_router(health.router, prefix="/api")
    application.include_router(chat.router, prefix="/api")

    css_dir = FRONTEND_DIR / "css"
    js_dir = FRONTEND_DIR / "js"
    index_file = FRONTEND_DIR / "index.html"
    if css_dir.is_dir():
        application.mount("/css", StaticFiles(directory=css_dir), name="frontend-css")
    if js_dir.is_dir():
        application.mount("/js", StaticFiles(directory=js_dir), name="frontend-js")
    if index_file.is_file():

        @application.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            return FileResponse(index_file, media_type="text/html")

    return application


app = create_app()
