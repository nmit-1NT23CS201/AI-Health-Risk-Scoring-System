"""Hale API (V2): preventive health risk screening.

Run with:  uvicorn backend.api.main:app --reload

A failed model-registry load never takes the process down: errors are logged as structured JSON
(server-side only; clients get a generic message), `/v2/health`, `/v2/predict`, `/v2/model-metrics`
and `/v2/features/*` return 503, and history endpoints (database only) keep working.

Hardening (see backend/api/v2/security.py): request bodies above MAX_REQUEST_BYTES get 413,
POST /v2/predict is rate-limited per client address (PREDICT_RATE_LIMIT_PER_MINUTE, 429), every
response carries security headers, and the interactive docs are disabled when APP_ENV=production.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from backend.api.v2.errors import RegistryLoadError, V2Error, v2_error_handler, validation_error_handler
from backend.api.v2.registry import load_registry, log_event
from backend.api.v2.router import router as v2_router
from backend.api.v2.security import (
    BodySizeLimitMiddleware,
    PredictRateLimitMiddleware,
    SecurityHeadersMiddleware,
)
from backend.database.database import create_v2_tables

# Load the git-ignored .env (DATABASE_URL, CORS_ORIGINS). Variables already set in the environment win.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

API_VERSION = "2.0"
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"


def cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip() or DEFAULT_CORS_ORIGINS
    return [o.strip() for o in raw.split(",") if o.strip()]


def docs_enabled() -> bool:
    """Swagger/ReDoc/OpenAPI are a development aid; off when APP_ENV=production."""
    return os.getenv("APP_ENV", "").strip().lower() != "production"


def _load_v2(app_: FastAPI) -> None:
    try:  # history storage is independent of the model registry
        create_v2_tables()
    except Exception as exc:
        # type only: driver messages can include connection details
        log_event("v2_history_init_failed", logging.ERROR, reason=type(exc).__name__)
    app_.state.v2_registry = None
    app_.state.v2_startup_errors = []
    try:
        app_.state.v2_registry = load_registry()
        log_event("v2_ready", configs=len(app_.state.v2_registry.bundles))
    except RegistryLoadError as exc:
        app_.state.v2_startup_errors = exc.reasons
        log_event("v2_startup_failed", logging.ERROR, reasons=exc.reasons)
    except Exception as exc:  # unexpected failure: stay up, report 503
        app_.state.v2_startup_errors = [f"{type(exc).__name__}: {exc}"]
        log_event("v2_startup_failed", logging.ERROR, reasons=app_.state.v2_startup_errors)


@asynccontextmanager
async def v2_lifespan(app_: FastAPI):
    _load_v2(app_)
    yield


_DOCS = docs_enabled()
app = FastAPI(
    title="Hale API",
    version=API_VERSION,
    lifespan=v2_lifespan,
    docs_url="/docs" if _DOCS else None,
    redoc_url="/redoc" if _DOCS else None,
    openapi_url="/openapi.json" if _DOCS else None,
)

# Middleware runs outermost-last-added: headers wrap everything (incl. 413/429), then CORS (so
# browsers can read error responses), then the size limit, then the rate limit.
app.add_middleware(PredictRateLimitMiddleware)
app.add_middleware(BodySizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=False,  # no cookies are used; the client id travels in a header
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Accept", "X-Client-ID"],
    expose_headers=["Retry-After"],
)
app.add_middleware(SecurityHeadersMiddleware)
app.add_exception_handler(V2Error, v2_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)
app.include_router(v2_router)  # router defines the /v2 prefix


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "version": API_VERSION}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": API_VERSION}