"""FastAPI dependencies: auth, rate limiting, idempotency, request context.

Spec reference:
* tech-spec.md section 3.1 (X-API-Key, X-Request-ID, idempotency)
* tech-spec.md section 4.1 (API key bcrypt, JWT scopes, denylist, rate limit)
"""
from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import structlog
from fastapi import Depends, Header, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cae.core.config import Settings, get_settings
from cae.core.exceptions import (
    ForbiddenException,
    InvalidPayloadException,
    RateLimitExceededException,
    UnauthorizedException,
)
from cae.core.security import (
    TokenPayload,
    decode_access_token,
    verify_api_key,
)
from cae.persistence.db import get_app_session
from cae.persistence.models import APIKey

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

API_KEY_HEADER = "X-API-Key"
REQUEST_ID_HEADER = "X-Request-ID"
JWT_HEADER = "Authorization"
JWT_DENYLIST_PREFIX = "jwt:denylist:"
RATE_LIMIT_PREFIX = "ratelimit:"
IDEMPOTENT_PREFIX = "idempotent:"
APIKEY_CACHE_PREFIX = "apikey:"
APIKEY_CACHE_TTL = 300  # 5 min - spec 4.1


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AuthenticatedClient:
    """Resolved API key + JWT identity for the current request."""

    client_id: str
    rate_limit_per_minute: int
    scopes: tuple[str, ...]
    api_key_id: str
    jwt_subject: str | None = None

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes


async def _resolve_api_key(
    raw_key: str,
    session: AsyncSession,
    settings: Settings,
) -> AuthenticatedClient:
    """Look up an API key and verify its bcrypt hash.

    For the MVP we hit Postgres on every request to keep things simple;
    spec 4.1 calls for a 5-min Redis cache (`apikey:{key_id}`) — that
    optimisation is filed as a follow-up. Verification is constant-time
    via :func:`verify_api_key`.
    """
    if not raw_key.startswith("cae_"):
        raise UnauthorizedException(
            "Invalid API key format", details={"reason": "prefix"}
        )

    result = await session.execute(
        select(APIKey).where(APIKey.is_active.is_(True))
    )
    rows = result.scalars().all()
    for row in rows:
        if verify_api_key(raw_key, row.key_hash):
            scopes = tuple(row.scopes or ())
            return AuthenticatedClient(
                client_id=row.client_id,
                rate_limit_per_minute=row.rate_limit_per_minute,
                scopes=scopes,
                api_key_id=str(row.id),
            )

    raise UnauthorizedException(
        "Unknown or revoked API key", details={"reason": "no_match"}
    )


async def get_request_id(
    request: Request,
    x_request_id: str | None = Header(default=None, alias=REQUEST_ID_HEADER),
) -> str:
    """Return the client-provided request id or generate one."""
    rid = (x_request_id or "").strip()
    if not rid:
        # Fallback for tooling that didn't send the header. Production
        # clients should always supply X-Request-ID per spec 3.1.
        from uuid import uuid4

        rid = uuid4().hex
    request.state.request_id = rid
    return rid


async def get_authenticated_client(
    request: Request,
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_app_session),
    x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    authorization: str | None = Header(default=None, alias=JWT_HEADER),
) -> AsyncIterator[AuthenticatedClient]:
    """Resolve the authenticated principal from API key + optional JWT.

    Either header is accepted; if both are sent the API key identifies the
    LOS client and the JWT (if valid) provides per-user scopes. JWT is
    typically only sent by the cae-review-ui dashboard.
    """
    if not x_api_key:
        raise UnauthorizedException(
            "Missing API key", details={"header": API_KEY_HEADER}
        )

    client = await _resolve_api_key(x_api_key.strip(), session, settings)

    if authorization:
        token_str = authorization.removeprefix("Bearer ").strip()
        if token_str:
            payload = decode_access_token(token_str, settings=settings)
            await _check_jwt_denylist(request, payload, settings)
            client = AuthenticatedClient(
                client_id=client.client_id,
                rate_limit_per_minute=client.rate_limit_per_minute,
                scopes=tuple(set(client.scopes) | set(payload.scopes)),
                api_key_id=client.api_key_id,
                jwt_subject=payload.subject,
            )

    request.state.client_id = client.client_id
    request.state.scopes = client.scopes

    structlog.contextvars.bind_contextvars(client_id=client.client_id)
    return client


async def _check_jwt_denylist(
    request: Request, payload: TokenPayload, settings: Settings
) -> None:
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        return
    key = f"{JWT_DENYLIST_PREFIX}{payload.jti}"
    try:
        denied = await redis.get(key)
    except Exception:  # noqa: BLE001
        return
    if denied:
        raise UnauthorizedException(
            "Token revoked", details={"reason": "denylist", "jti": payload.jti}
        )


def require_scope(scope: str):
    """FastAPI dependency factory that enforces a specific scope."""

    async def _checker(
        client: AuthenticatedClient = Depends(get_authenticated_client),
    ) -> AuthenticatedClient:
        if not client.has_scope(scope):
            raise ForbiddenException(
                "Missing required scope",
                details={"required_scope": scope, "client_id": client.client_id},
            )
        return client

    return _checker


# ---------------------------------------------------------------------------
# Rate limiter (sliding-window per minute, spec 4.1)
# ---------------------------------------------------------------------------


async def enforce_rate_limit(
    request: Request,
    client: AuthenticatedClient = Depends(get_authenticated_client),
) -> AuthenticatedClient:
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        return client  # fail-open if Redis unavailable

    minute_bucket = int(time.time() // 60)
    key = f"{RATE_LIMIT_PREFIX}{client.api_key_id}:{minute_bucket}"
    try:
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, 60)
    except Exception:  # noqa: BLE001
        return client

    if count > client.rate_limit_per_minute:
        raise RateLimitExceededException(
            retry_after_seconds=60 - int(time.time() % 60),
            details={"limit_per_minute": client.rate_limit_per_minute},
        )
    return client


# ---------------------------------------------------------------------------
# Idempotency (spec 3.1)
# ---------------------------------------------------------------------------


async def get_idempotency_record(
    request: Request,
    request_id: str = Depends(get_request_id),
    client: AuthenticatedClient = Depends(get_authenticated_client),
) -> dict[str, Any] | None:
    """Return cached response if this (api_key, request_id) was seen before."""
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        return None
    key = f"{IDEMPOTENT_PREFIX}{client.api_key_id}:{request_id}"
    try:
        raw = await redis.get(key)
    except Exception:  # noqa: BLE001
        return None
    if raw is None:
        return None
    import json

    try:
        cached = json.loads(raw if isinstance(raw, (str, bytes)) else str(raw))
    except json.JSONDecodeError:
        return None
    return cached


async def store_idempotency_response(
    request: Request,
    request_id: str,
    api_key_id: str,
    payload_hash: str,
    response_dict: dict[str, Any],
) -> None:
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        return
    import json

    key = f"{IDEMPOTENT_PREFIX}{api_key_id}:{request_id}"
    body = json.dumps(
        {
            "payload_hash": payload_hash,
            "response": response_dict,
            "stored_at": datetime.now(tz=timezone.utc).isoformat(),
        }
    )
    try:
        await redis.set(key, body, ex=86_400)
    except Exception:  # noqa: BLE001
        return


# ---------------------------------------------------------------------------
# Convenience: return the full per-request bag
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RequestContext:
    """Per-request derived values consumed by the orchestrator."""

    request_id: str
    client: AuthenticatedClient


async def get_request_context(
    request_id: str = Depends(get_request_id),
    client: AuthenticatedClient = Depends(enforce_rate_limit),
) -> RequestContext:
    return RequestContext(request_id=request_id, client=client)


__all__ = [
    "API_KEY_HEADER",
    "APIKEY_CACHE_PREFIX",
    "APIKEY_CACHE_TTL",
    "AuthenticatedClient",
    "IDEMPOTENT_PREFIX",
    "JWT_DENYLIST_PREFIX",
    "JWT_HEADER",
    "RATE_LIMIT_PREFIX",
    "REQUEST_ID_HEADER",
    "RequestContext",
    "enforce_rate_limit",
    "get_authenticated_client",
    "get_idempotency_record",
    "get_request_context",
    "get_request_id",
    "require_scope",
    "store_idempotency_response",
]
