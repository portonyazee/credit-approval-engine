"""FastAPI application factory + lifespan wiring.

Spec reference:
* tech-spec.md section 1.1 (cae-api standalone REST service)
* tech-spec.md section 4.3 (structured logging + metrics + tracing)
* tech-spec.md section 4.6 (deployment)

Boots on startup:
* Configure structlog
* Initialise async DB engines (cae_app + cae_features)
* Connect Redis pool
* Load LightGBM model into memory
* Warm rule engine + decision policy YAML
* Build singleton SLIK client + circuit breaker
* Register routers + middleware + exception handlers

Tear down cleanly on shutdown.
"""
from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram
from redis.asyncio import Redis as AsyncRedis

from cae.api.deps import REQUEST_ID_HEADER
from cae.api.routes_audit import router as audit_router
from cae.api.routes_credit import router as credit_router
from cae.api.routes_health import router as health_router
from cae.api.routes_review import router as review_router
from cae.api.schemas import ErrorEnvelope, ErrorPayload
from cae.core.config import get_settings
from cae.core.exceptions import CAEException
from cae.core.logging import configure_logging, get_logger
from cae.decision.policy import DecisionPolicy
from cae.integrations.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
)
from cae.integrations.slik_client import SlikClient
from cae.persistence.db import dispose_engines, init_engines
from cae.rules.engine import RuleEngine
from cae.scoring.model_loader import get_model_loader
from cae.scoring.predictor import LightGBMPredictor
from cae.scoring.thinfile import ThinFilePredictor

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prometheus metrics (spec 4.3.2 - subset registered at startup)
# ---------------------------------------------------------------------------


REQUESTS_TOTAL = Counter(
    "cae_requests_total",
    "Total HTTP requests",
    ["endpoint", "status_code", "outcome"],
)
REQUEST_DURATION = Histogram(
    "cae_request_duration_seconds",
    "Latency per endpoint",
    ["endpoint", "outcome"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0),
)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings)
    logger.info("cae_api_starting", env=settings.app_env)

    init_engines(settings)

    redis = AsyncRedis.from_url(
        settings.redis_url.get_secret_value(),
        decode_responses=False,
    )
    app.state.redis = redis

    app.state.rule_engine = RuleEngine.from_yaml()
    app.state.decision_policy = DecisionPolicy.from_yaml()

    model = get_model_loader(settings).load_active()
    app.state.predictor = LightGBMPredictor(model=model)
    app.state.thinfile_predictor = ThinFilePredictor()

    breaker = CircuitBreaker(
        redis,
        CircuitBreakerConfig(
            name="slik",
            failure_threshold=settings.slik_circuit_breaker_threshold,
            recovery_timeout_seconds=60,
        ),
    )
    http_client = httpx.AsyncClient(
        base_url=str(settings.slik_base_url),
        timeout=settings.slik_timeout_seconds,
        headers={
            "Authorization": f"Bearer {settings.slik_api_key.get_secret_value()}",
            "Accept": "application/json",
        },
    )
    app.state.slik_http = http_client
    app.state.slik_client = SlikClient(
        redis,
        settings=settings,
        http_client=http_client,
        breaker=breaker,
    )

    logger.info(
        "cae_api_ready",
        model_version=model.version,
        rule_version=app.state.rule_engine.config_version,
        policy_version=app.state.decision_policy.version,
    )

    try:
        yield
    finally:
        logger.info("cae_api_shutting_down")
        try:
            await http_client.aclose()
        except Exception:
            pass
        try:
            await redis.aclose()
        except Exception:
            pass
        await dispose_engines()
        logger.info("cae_api_shutdown_complete")


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
    request.state.request_id = request_id
    structlog.contextvars.bind_contextvars(request_id=request_id)

    start = time.perf_counter()
    outcome = "ok"
    try:
        response = await call_next(request)
        outcome = str(response.status_code // 100) + "xx"
        return response
    except Exception:
        outcome = "5xx"
        raise
    finally:
        duration = time.perf_counter() - start
        endpoint = request.url.path
        REQUESTS_TOTAL.labels(
            endpoint=endpoint,
            status_code=outcome,
            outcome="ok",
        ).inc()
        REQUEST_DURATION.labels(endpoint=endpoint, outcome=outcome).observe(duration)
        structlog.contextvars.clear_contextvars()


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


def _envelope(code: str, message: str, details: dict, request: Request, status_code: int):
    body = ErrorEnvelope(
        error=ErrorPayload(
            code=code,
            message=message,
            details=details or {},
            request_id=getattr(request.state, "request_id", None),
            timestamp=datetime.now(tz=timezone.utc),
        )
    )
    headers = {}
    if status_code == 429:
        headers["Retry-After"] = str(details.get("retry_after_seconds", 60))
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers=headers,
    )


async def cae_exception_handler(request: Request, exc: CAEException):
    logger.warning(
        "cae_exception",
        code=exc.code,
        status=exc.http_status,
        details=exc.details,
    )
    return _envelope(exc.code, exc.message, exc.details, request, exc.http_status)


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
):
    return _envelope(
        "INVALID_PAYLOAD",
        "Request payload failed validation",
        {"errors": exc.errors()},
        request,
        400,
    )


async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled_exception", error=exc.__class__.__name__)
    return _envelope(
        "INTERNAL_ERROR",
        "An unexpected error occurred",
        {"error": exc.__class__.__name__},
        request,
        500,
    )


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    app = FastAPI(
        title="Credit Approval Engine (CAE)",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.middleware("http")(request_context_middleware)

    app.add_exception_handler(CAEException, cae_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    app.include_router(credit_router, prefix="/api/v1", tags=["credit"])
    app.include_router(audit_router, prefix="/api/v1", tags=["audit"])
    app.include_router(review_router, prefix="/api/v1", tags=["review"])
    app.include_router(health_router, tags=["health"])

    return app


app = create_app()


def run() -> None:
    """Console-script entrypoint (`cae-api`)."""
    import uvicorn

    uvicorn.run(
        "cae.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_config=None,
    )


__all__ = ["app", "create_app", "run"]
