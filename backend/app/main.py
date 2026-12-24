"""FastAPI application entrypoint for the Nexora AI backend."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import chat, health
from app.core.config import REPO_ROOT, Settings, get_settings
from app.core.exceptions import AIError
from app.services.ai import AIProvider, create_ai_provider

logger = logging.getLogger(__name__)
FRONTEND_DIR = REPO_ROOT / "frontend"


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def create_app(
    *,
    settings: Settings | None = None,
    ai_provider: AIProvider | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings.app_log_level)

    resolved_provider = ai_provider or create_ai_provider(resolved_settings)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s (env=%s, provider=%s, model=%s, configured=%s)",
            resolved_settings.app_name,
            resolved_settings.app_env,
            resolved_provider.provider_name,
            resolved_provider.model_name,
            resolved_provider.is_configured,
        )
        try:
            yield
        finally:
            provider: AIProvider | None = getattr(
                app_instance.state, "ai_provider", None
            )
            if provider is not None:
                await provider.aclose()

    application = FastAPI(
        title=f"{resolved_settings.app_name} API",
        version="0.1.0",
        description="Backend intelligence API for Nexora AI.",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.ai_provider = resolved_provider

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
