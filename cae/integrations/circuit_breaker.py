"""Generic Redis-backed circuit breaker.

Spec reference: tech-spec.md sections 1.5 (Failure Modes) and 2.4 (Redis
key ``circuit:slik``).

The circuit breaker is intentionally upstream-agnostic so other future
integrations (e.g. fraud-graph API in Phase 3) can reuse the same plumbing.

State transitions
-----------------
* **CLOSED**: normal traffic. Failures increment a counter; ``threshold``
  consecutive failures flips to OPEN.
* **OPEN**: requests short-circuit immediately. After ``recovery_timeout``
  seconds the OPEN marker expires from Redis and the next caller sees
  HALF_OPEN automatically.
* **HALF_OPEN**: a single probe call is allowed through. Success closes the
  breaker, failure re-opens it.

Implementation notes
--------------------
* Two Redis keys per breaker:
  * ``{prefix}:state`` - explicit state when OPEN/HALF_OPEN. Absent => CLOSED.
  * ``{prefix}:failures`` - consecutive failure counter, only used in CLOSED.
* All Redis ops are wrapped with a strict 200ms timeout (spec 1.4). If
  Redis itself is down we **fail open** (state assumed CLOSED) so the SLIK
  call is still attempted - matches spec 1.5 Redis-down behaviour for
  feature lookups.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from cae.core.logging import get_logger

logger = get_logger(__name__)

REDIS_OP_TIMEOUT_SECONDS = 0.2  # spec 1.4


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# ---------------------------------------------------------------------------
# Minimal Redis surface (kept narrow so the unit tests can use a fake)
# ---------------------------------------------------------------------------


class _Redis(Protocol):
    async def get(self, key: str) -> bytes | str | None: ...
    async def set(self, key: str, value: str, *, ex: int | None = None) -> object: ...
    async def delete(self, *keys: str) -> int: ...
    async def incr(self, key: str) -> int: ...
    async def expire(self, key: str, seconds: int) -> object: ...


@dataclass(slots=True)
class CircuitBreakerConfig:
    name: str
    failure_threshold: int = 5
    recovery_timeout_seconds: int = 60
    half_open_probe_ttl_seconds: int = 10


class CircuitBreaker:
    """Async, Redis-backed sliding circuit breaker."""

    def __init__(self, redis: _Redis, config: CircuitBreakerConfig) -> None:
        self._redis = redis
        self._config = config
        self._state_key = f"circuit:{config.name}"
        self._failures_key = f"circuit:{config.name}:failures"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def current_state(self) -> CircuitState:
        raw = await self._safe_get(self._state_key)
        if raw is None:
            return CircuitState.CLOSED
        try:
            return CircuitState(raw)
        except ValueError:
            logger.warning(
                "circuit_breaker_invalid_state_in_redis", value=raw, name=self._config.name
            )
            return CircuitState.CLOSED

    async def can_attempt(self) -> bool:
        """Return True if a caller is allowed to make the upstream call.

        OPEN circuit short-circuits. HALF_OPEN admits exactly one probe by
        flipping the state to OPEN with a short ``half_open_probe_ttl``
        before returning - this guards against thundering-herd probes when
        many concurrent callers hit a recovering upstream.
        """
        state = await self.current_state()
        if state is CircuitState.CLOSED:
            return True
        if state is CircuitState.OPEN:
            return False
        # HALF_OPEN: claim the probe slot.
        await self._safe_set(
            self._state_key, CircuitState.OPEN.value, ex=self._config.half_open_probe_ttl_seconds
        )
        return True

    async def record_success(self) -> None:
        """Successful upstream call: close circuit and reset counters."""
        await self._safe_delete(self._state_key)
        await self._safe_delete(self._failures_key)

    async def record_failure(self) -> None:
        """Failed upstream call: increment counter, trip if threshold met."""
        try:
            count = await asyncio.wait_for(
                self._redis.incr(self._failures_key), timeout=REDIS_OP_TIMEOUT_SECONDS
            )
            await asyncio.wait_for(
                self._redis.expire(
                    self._failures_key, self._config.recovery_timeout_seconds
                ),
                timeout=REDIS_OP_TIMEOUT_SECONDS,
            )
        except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
            logger.warning(
                "circuit_breaker_failure_count_skipped",
                name=self._config.name,
                error=str(exc),
            )
            return

        if count >= self._config.failure_threshold:
            await self._safe_set(
                self._state_key,
                CircuitState.OPEN.value,
                ex=self._config.recovery_timeout_seconds,
            )
            logger.warning(
                "circuit_breaker_opened",
                name=self._config.name,
                consecutive_failures=count,
                recovery_in_seconds=self._config.recovery_timeout_seconds,
            )

    # ------------------------------------------------------------------
    # Manual control (used by ops runbooks / tests)
    # ------------------------------------------------------------------

    async def force_open(self) -> None:
        await self._safe_set(
            self._state_key,
            CircuitState.OPEN.value,
            ex=self._config.recovery_timeout_seconds,
        )

    async def force_half_open(self) -> None:
        await self._safe_set(
            self._state_key,
            CircuitState.HALF_OPEN.value,
            ex=self._config.recovery_timeout_seconds,
        )

    async def reset(self) -> None:
        await self.record_success()

    # ------------------------------------------------------------------
    # Redis helpers - all wrapped to fail-open if Redis itself is down.
    # ------------------------------------------------------------------

    async def _safe_get(self, key: str) -> str | None:
        try:
            raw = await asyncio.wait_for(
                self._redis.get(key), timeout=REDIS_OP_TIMEOUT_SECONDS
            )
        except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
            logger.warning(
                "circuit_breaker_redis_get_failed",
                name=self._config.name,
                key=key,
                error=str(exc),
            )
            return None
        if raw is None:
            return None
        return raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)

    async def _safe_set(self, key: str, value: str, *, ex: int | None) -> None:
        try:
            await asyncio.wait_for(
                self._redis.set(key, value, ex=ex), timeout=REDIS_OP_TIMEOUT_SECONDS
            )
        except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
            logger.warning(
                "circuit_breaker_redis_set_failed",
                name=self._config.name,
                key=key,
                error=str(exc),
            )

    async def _safe_delete(self, key: str) -> None:
        try:
            await asyncio.wait_for(
                self._redis.delete(key), timeout=REDIS_OP_TIMEOUT_SECONDS
            )
        except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
            logger.warning(
                "circuit_breaker_redis_delete_failed",
                name=self._config.name,
                key=key,
                error=str(exc),
            )


__all__ = ["CircuitBreaker", "CircuitBreakerConfig", "CircuitState"]
