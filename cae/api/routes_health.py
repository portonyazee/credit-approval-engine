"""Health & metrics endpoints.

Spec reference:
* tech-spec.md section 3.2 (/health, /health/ready)
* tech-spec.md section 4.3.2 (Prometheus /metrics)
"""
from __future__ import annotations

from fastapi import APIRouter, Request, Response, status
from sqlalchemy import text

from cae.api.schemas import HealthResponse
from cae.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def liveness() -> HealthResponse:
    return HealthResponse(status="ok", components={})


# ---------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------


@router.get(
    "/health/ready",
    response_model=HealthResponse,
    summary="Readiness probe (checks DB, Redis, model)",
)
async def readiness(request: Request, response: Response) -> HealthResponse:
    components: dict[str, str] = {}
    healthy = True

    # DB ping
    try:
        from cae.persistence.db import app_session_scope

        async with app_session_scope() as s:
            await s.execute(text("SELECT 1"))
        components["postgres_app"] = "ok"
    except Exception as exc:  # noqa: BLE001
        components["postgres_app"] = f"down: {exc.__class__.__name__}"
        healthy = False

    # Redis ping
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        components["redis"] = "missing"
        healthy = False
    else:
        try:
            pong = await redis.ping()
            components["redis"] = "ok" if pong else "no_pong"
            if not pong:
                healthy = False
        except Exception as exc:  # noqa: BLE001
            components["redis"] = f"down: {exc.__class__.__name__}"
            healthy = False

    # Model ready
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None or predictor.model is None:
        components["model"] = "not_loaded"
        healthy = False
    else:
        components["model"] = predictor.model.version

    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(status="degraded", components=components)
    return HealthResponse(status="ok", components=components)


# ---------------------------------------------------------------------------
# Prometheus exposition
# ---------------------------------------------------------------------------


@router.get("/metrics", summary="Prometheus exposition")
async def metrics() -> Response:
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


__all__ = ["router"]
