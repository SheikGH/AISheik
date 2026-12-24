"""
FastAPI entrypoint (Phase 6 — simple style).

Run:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.knowledge_routes import router as knowledge_router
from app.api.routes import router as ai_router
from app import config
from app.deployment_secrets import ensure_deployment_secrets, is_deployed_environment
from app.graph.checkpointer import (
    CheckpointerInitError,
    get_active_backend,
    init_checkpointer,
    shutdown_checkpointer,
)
from app.observability.langsmith_setup import configure_langsmith
from app.services.exceptions import classify_ai_error, current_chat_route

# --- setup logging ---
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Staging and Production refuse Development secrets before the process listens.
# An unset AI_ENVIRONMENT is the Windows development path and is left alone.
ensure_deployment_secrets()
_docs_enabled = not is_deployed_environment()

# --- optional LangSmith (never blocks startup; chatbot works when tracing is off) ---
configure_langsmith()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Step 1: open the configured LangGraph checkpointer (memory or sqlite)
    try:
        await init_checkpointer()
    except CheckpointerInitError:
        logger.exception(
            "LangGraph checkpointer failed to start | category=checkpoint_failure correlation=- route=-"
        )
        raise
    logger.info(
        "AI service ready | model=%s | ollama=%s | checkpointer=%s",
        config.OLLAMA_MODEL,
        config.OLLAMA_BASE_URL,
        get_active_backend(),
    )
    yield
    # Step 2: close SQLite (if any) so the process can exit cleanly
    await shutdown_checkpointer()


# --- create app ---
app = FastAPI(
    title="E-Commerce AI Service",
    description="Simple local Ollama chatbot (learning phase).",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
)

# --- routes ---
app.include_router(ai_router)
app.include_router(knowledge_router)


@app.get("/", tags=["meta"])
async def root():
    return {
        "service": "ecommerce-ai-service",
        "status": "running",
        "docs": "/docs" if _docs_enabled else None,
        "configured_model": config.OLLAMA_MODEL,
        "checkpointer_backend": get_active_backend(),
    }


# --- safe errors: never return internal secrets/stack traces to clients ---
def _request_correlation(request: Request) -> str:
    return (request.headers.get("x-correlation-id") or "").strip() or "-"


@app.exception_handler(StarletteHTTPException)
async def handle_http_error(request: Request, exc: StarletteHTTPException):
    # Auth and validation are rejected before the chat except-blocks log them.
    # Chat, Ollama, and deadline errors already log their own category.
    if exc.status_code in (400, 401, 403, 422) and exc.__cause__ is None:
        if exc.status_code == 401:
            category = "authentication"
        elif exc.status_code == 403:
            category = "authorization"
        else:
            category = "validation"
        logger.warning(
            "AI request rejected | category=%s correlation=%s route=%s status=%s",
            category,
            _request_correlation(request),
            current_chat_route(),
            exc.status_code,
        )
    # Keep normal API errors (404/422/503...) as-is
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception):
    logger.exception(
        "Unexpected error on %s %s | category=%s correlation=%s route=%s",
        request.method,
        request.url.path,
        classify_ai_error(exc),
        _request_correlation(request),
        current_chat_route(),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred."},
    )
