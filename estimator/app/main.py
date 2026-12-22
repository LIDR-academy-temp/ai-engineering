from contextlib import asynccontextmanager
from pathlib import Path

import structlog

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.observability import (
    REQUEST_ID_HEADER,
    RequestContextMiddleware,
    configure_logging,
    enabled_backends,
    json_output,
    shutdown_observability,
)
from app.routers import estimations

# At import time, so events logged before startup (e.g. by the wrapper) use it too.
configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    log = structlog.get_logger()
    settings = get_settings()
    log.info(
        "application_started",
        log_format="json" if json_output(settings) else "console",
        observability_backends=sorted(enabled_backends(settings)),
    )
    yield
    log.info("application_shutdown")
    shutdown_observability()


app = FastAPI(
    title="Software Estimation CAG Service",
    description="AI-powered software estimation service using Cache Augmented Generation architecture",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[REQUEST_ID_HEADER],
)
# Added last so it wraps everything: every event of a request carries its request_id.
app.add_middleware(RequestContextMiddleware)

app.include_router(estimations.router)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/health")
async def health_check() -> dict:
    """Return service health status."""
    settings = get_settings()
    return {
        "status": "healthy",
        "version": "0.1.0",
        "environment": settings.APP_ENV,
    }
