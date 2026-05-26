"""Unit tests for ``cae.integrations.circuit_breaker.CircuitBreaker``."""
from __future__ import annotations

import pytest

from cae.integrations.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
)
from tests.fixtures.rule_context import FakeRedis


def _make(redis: FakeRedis | None = None, **overrides) -> CircuitBreaker:
    redis = redis or FakeRedis()
    cfg = CircuitBreakerConfig(
        name="test",
        failure_threshold=overrides.get("failure_threshold", 3),
        recovery_timeout_seconds=overrides.get("recovery_timeout_seconds", 60),
        half_open_probe_ttl_seconds=overrides.get("half_open_probe_ttl_seconds", 5),
    )
    return CircuitBreaker(redis, cfg)


@pytest.mark.asyncio
async def test_default_state_is_closed_when_redis_empty():
    breaker = _make()
    assert await breaker.current_state() is CircuitState.CLOSED
    assert await breaker.can_attempt() is True


@pytest.mark.asyncio
async def test_failures_below_threshold_keep_circuit_closed():
    breaker = _make(failure_threshold=3)
    await breaker.record_failure()
    await breaker.record_failure()
    assert await breaker.current_state() is CircuitState.CLOSED
    assert await breaker.can_attempt() is True


@pytest.mark.asyncio
async def test_threshold_failures_open_circuit():
    breaker = _make(failure_threshold=3)
    for _ in range(3):
        await breaker.record_failure()
    assert await breaker.current_state() is CircuitState.OPEN
    assert await breaker.can_attempt() is False


@pytest.mark.asyncio
async def test_record_success_resets_breaker():
    breaker = _make(failure_threshold=2)
    await breaker.record_failure()
    await breaker.record_failure()
    assert await breaker.current_state() is CircuitState.OPEN

    await breaker.record_success()
    assert await breaker.current_state() is CircuitState.CLOSED
    assert await breaker.can_attempt() is True


@pytest.mark.asyncio
async def test_force_half_open_admits_single_probe():
    redis = FakeRedis()
    breaker = _make(redis)
    await breaker.force_half_open()
    assert await breaker.current_state() is CircuitState.HALF_OPEN

    # First caller: probe slot granted, state flips to OPEN-with-short-TTL.
    assert await breaker.can_attempt() is True
    assert await breaker.current_state() is CircuitState.OPEN

    # Second concurrent caller: short-circuited.
    assert await breaker.can_attempt() is False


@pytest.mark.asyncio
async def test_redis_failure_falls_open_to_closed():
    """Redis itself down should not cause the breaker to artificially OPEN."""

    class BrokenRedis:
        async def get(self, key):  # noqa: ARG002
            raise RuntimeError("redis down")

        async def set(self, key, value, *, ex=None):  # noqa: ARG002
            raise RuntimeError("redis down")

        async def delete(self, *keys):  # noqa: ARG002
            raise RuntimeError("redis down")

        async def incr(self, key):  # noqa: ARG002
            raise RuntimeError("redis down")

        async def expire(self, key, seconds):  # noqa: ARG002
            raise RuntimeError("redis down")

    breaker = CircuitBreaker(
        BrokenRedis(),  # type: ignore[arg-type]
        CircuitBreakerConfig(name="x", failure_threshold=2),
    )
    assert await breaker.current_state() is CircuitState.CLOSED
    assert await breaker.can_attempt() is True
    # record_failure must not crash even if Redis is broken.
    await breaker.record_failure()


@pytest.mark.asyncio
async def test_force_open_overrides_state():
    breaker = _make()
    await breaker.force_open()
    assert await breaker.current_state() is CircuitState.OPEN
    assert await breaker.can_attempt() is False


@pytest.mark.asyncio
async def test_invalid_state_in_redis_treated_as_closed(caplog):
    redis = FakeRedis({"circuit:test": "garbage"})
    breaker = _make(redis)
    assert await breaker.current_state() is CircuitState.CLOSED
