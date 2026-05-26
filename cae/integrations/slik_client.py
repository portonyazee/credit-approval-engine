"""SLIK OJK API client.

Spec reference:
* tech-spec.md section 1.5 (SLIK failure modes -> circuit breaker -> thin-file
  fallback)
* tech-spec.md section 2.4 (``slik:{nik_hash}`` Redis cache, 24h TTL)
* tech-spec.md section 1.4 (3 second timeout)

The client is the only module in CAE that talks to the SLIK upstream. It
exposes a single coroutine :meth:`SlikClient.fetch_realtime_with_cache`
that the pipeline orchestrator awaits before building features. Failures
are mapped to :class:`UpstreamSlikUnavailableException` /
:class:`CircuitBreakerOpenException` so the pipeline can short-circuit to
the thin-file fallback path without losing audit context.

Cache behaviour
---------------
* Cache hit: returned immediately, breaker untouched.
* Cache miss + upstream success: payload stored with TTL.
* Cache miss + upstream failure: counted toward breaker threshold.
* Breaker OPEN: short-circuit raise without touching upstream or cache.
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import httpx

from cae.core.config import Settings, get_settings
from cae.core.exceptions import (
    CircuitBreakerOpenException,
    UpstreamSlikUnavailableException,
)
from cae.core.logging import get_logger
from cae.integrations.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
)

logger = get_logger(__name__)

SLIK_CACHE_TTL_SECONDS = 86_400  # 24h, spec 2.4
CIRCUIT_NAME = "slik"


# ---------------------------------------------------------------------------
# Redis surface (matches FakeRedis used in tests)
# ---------------------------------------------------------------------------


class _Redis(Protocol):
    async def get(self, key: str) -> bytes | str | None: ...
    async def set(self, key: str, value: str, *, ex: int | None = None) -> object: ...
    async def delete(self, *keys: str) -> int: ...
    async def incr(self, key: str) -> int: ...
    async def expire(self, key: str, seconds: int) -> object: ...


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


HttpClientFactory = Callable[[], Awaitable[httpx.AsyncClient]] | Callable[[], httpx.AsyncClient]


class SlikClient:
    """Async client for the SLIK OJK upstream."""

    def __init__(
        self,
        redis: _Redis,
        *,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._redis = redis
        self._http = http_client
        self._owned_http = http_client is None
        self._breaker = breaker or CircuitBreaker(
            redis,
            CircuitBreakerConfig(
                name=CIRCUIT_NAME,
                failure_threshold=self._settings.slik_circuit_breaker_threshold,
                recovery_timeout_seconds=60,
            ),
        )

    async def __aenter__(self) -> "SlikClient":
        if self._http is None:
            self._http = httpx.AsyncClient(
                base_url=str(self._settings.slik_base_url),
                timeout=self._settings.slik_timeout_seconds,
                headers={
                    "Authorization": (
                        f"Bearer {self._settings.slik_api_key.get_secret_value()}"
                    ),
                    "Accept": "application/json",
                },
            )
            self._owned_http = True
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._owned_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    @property
    def breaker(self) -> CircuitBreaker:
        return self._breaker

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def fetch_realtime_with_cache(
        self, nik: str, nik_hash: str
    ) -> dict[str, Any]:
        """Return the SLIK payload, hitting Redis cache first.

        Raises:
            CircuitBreakerOpenException: breaker is OPEN, no upstream call.
            UpstreamSlikUnavailableException: cache miss + upstream error.
        """
        cache_key = f"slik:{nik_hash}"

        # 1. Cache hit
        cached = await self._cache_get(cache_key)
        if cached is not None:
            logger.info("slik_cache_hit", nik_hash_short=nik_hash[:8])
            return cached

        # 2. Circuit breaker gate
        state = await self._breaker.current_state()
        if state is CircuitState.OPEN:
            allowed = await self._breaker.can_attempt()
            if not allowed:
                logger.warning("slik_circuit_open_short_circuited")
                raise CircuitBreakerOpenException(
                    "SLIK circuit breaker is OPEN",
                    details={"breaker": CIRCUIT_NAME, "state": state.value},
                )

        # 3. Upstream call
        try:
            payload = await self._call_upstream(nik)
        except UpstreamSlikUnavailableException as exc:
            await self._breaker.record_failure()
            raise exc

        await self._breaker.record_success()
        await self._cache_set(cache_key, payload)
        logger.info("slik_cache_miss_fetched", nik_hash_short=nik_hash[:8])
        return payload

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _call_upstream(self, nik: str) -> dict[str, Any]:
        if self._http is None:
            raise RuntimeError(
                "SlikClient.http not initialised. Use `async with SlikClient(...)`"
                " or pass http_client to the constructor."
            )

        try:
            response = await self._http.post(
                "/v1/slik/lookup",
                json={"nik": nik},
            )
        except httpx.TimeoutException as exc:
            logger.warning("slik_upstream_timeout", error=str(exc))
            raise UpstreamSlikUnavailableException(
                "SLIK OJK upstream timeout",
                details={"reason": "timeout"},
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("slik_upstream_transport_error", error=str(exc))
            raise UpstreamSlikUnavailableException(
                "SLIK OJK upstream transport error",
                details={"reason": "transport"},
            ) from exc

        if response.status_code >= 500:
            logger.warning(
                "slik_upstream_5xx",
                status_code=response.status_code,
            )
            raise UpstreamSlikUnavailableException(
                "SLIK OJK returned a 5xx response",
                details={"reason": "upstream_5xx", "status_code": response.status_code},
            )
        if response.status_code == 404:
            # Spec: a 404 means "no SLIK record" -> thin-file path, not a
            # circuit-breaker increment.
            return {"fasilitas": []}
        if response.status_code >= 400:
            raise UpstreamSlikUnavailableException(
                "SLIK OJK returned a 4xx response",
                details={
                    "reason": "upstream_4xx",
                    "status_code": response.status_code,
                },
            )

        try:
            return response.json()
        except ValueError as exc:
            raise UpstreamSlikUnavailableException(
                "SLIK OJK returned malformed JSON",
                details={"reason": "malformed_json"},
            ) from exc

    async def _cache_get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await asyncio.wait_for(self._redis.get(key), timeout=0.2)
        except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
            logger.warning("slik_cache_get_failed", key=key, error=str(exc))
            return None
        if raw is None:
            return None
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("slik_cache_corrupt_dropped", key=key)
            try:
                await asyncio.wait_for(self._redis.delete(key), timeout=0.2)
            except Exception:  # noqa: BLE001
                pass
            return None

    async def _cache_set(self, key: str, payload: dict[str, Any]) -> None:
        try:
            await asyncio.wait_for(
                self._redis.set(
                    key, json.dumps(payload), ex=SLIK_CACHE_TTL_SECONDS
                ),
                timeout=0.2,
            )
        except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
            logger.warning("slik_cache_set_failed", key=key, error=str(exc))


__all__ = ["CIRCUIT_NAME", "SLIK_CACHE_TTL_SECONDS", "SlikClient"]
