"""Unit tests for ``cae.integrations.slik_client.SlikClient``."""
from __future__ import annotations

import pytest
import httpx

from cae.core.exceptions import (
    CircuitBreakerOpenException,
    UpstreamSlikUnavailableException,
)
from cae.integrations.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
)
from cae.integrations.slik_client import SLIK_CACHE_TTL_SECONDS, SlikClient
from tests.fixtures.rule_context import FakeRedis


SAMPLE_SLIK_PAYLOAD: dict = {
    "fasilitas": [
        {"kolektibilitas": 1, "nama_pelapor": "Bank A"},
        {"kolektibilitas": 2, "nama_pelapor": "Bank B"},
    ],
    "extracted_at": "2026-05-26T11:00:00Z",
}


def _httpx_mock_client(handler) -> httpx.AsyncClient:
    """Build an AsyncClient that calls ``handler(request)`` instead of network."""
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://slik.test",
        timeout=1.0,
    )


def _make_breaker(redis: FakeRedis, threshold: int = 3) -> CircuitBreaker:
    return CircuitBreaker(
        redis,
        CircuitBreakerConfig(
            name="slik",
            failure_threshold=threshold,
            recovery_timeout_seconds=60,
        ),
    )


# ---------------------------------------------------------------------------
# Cache hit / miss
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cache_hit_returns_payload_without_upstream_call():
    redis = FakeRedis()
    nik_hash = "a" * 64
    import json
    await redis.set(f"slik:{nik_hash}", json.dumps(SAMPLE_SLIK_PAYLOAD))

    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(200, json={"oops": "should not be called"})

    client = SlikClient(
        redis,
        http_client=_httpx_mock_client(handler),
        breaker=_make_breaker(redis),
    )
    result = await client.fetch_realtime_with_cache(nik="3171012345670001", nik_hash=nik_hash)
    assert result == SAMPLE_SLIK_PAYLOAD
    assert call_count["n"] == 0


@pytest.mark.asyncio
async def test_cache_miss_calls_upstream_and_stores_payload():
    redis = FakeRedis()
    nik_hash = "b" * 64
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=SAMPLE_SLIK_PAYLOAD)

    client = SlikClient(
        redis,
        http_client=_httpx_mock_client(handler),
        breaker=_make_breaker(redis),
    )
    result = await client.fetch_realtime_with_cache(nik="3171012345670002", nik_hash=nik_hash)
    assert result == SAMPLE_SLIK_PAYLOAD
    assert len(captured) == 1

    # Cache primed for next call.
    cached_raw = await redis.get(f"slik:{nik_hash}")
    assert cached_raw is not None
    import json as _json
    assert _json.loads(cached_raw.decode()) == SAMPLE_SLIK_PAYLOAD


@pytest.mark.asyncio
async def test_cache_miss_with_404_returns_empty_facilities():
    """404 = applicant not in SLIK -> thin-file path, not a breaker increment."""
    redis = FakeRedis()
    nik_hash = "c" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "not found"})

    breaker = _make_breaker(redis)
    client = SlikClient(redis, http_client=_httpx_mock_client(handler), breaker=breaker)
    result = await client.fetch_realtime_with_cache(nik="3171012345670003", nik_hash=nik_hash)
    assert result == {"fasilitas": []}
    assert await breaker.current_state() is CircuitState.CLOSED


# ---------------------------------------------------------------------------
# Upstream failures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upstream_5xx_raises_and_increments_breaker():
    redis = FakeRedis()
    nik_hash = "d" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "service unavailable"})

    breaker = _make_breaker(redis, threshold=2)
    client = SlikClient(redis, http_client=_httpx_mock_client(handler), breaker=breaker)
    with pytest.raises(UpstreamSlikUnavailableException) as exc:
        await client.fetch_realtime_with_cache(nik="3171012345670004", nik_hash=nik_hash)
    assert exc.value.details["reason"] == "upstream_5xx"


@pytest.mark.asyncio
async def test_circuit_opens_after_threshold_failures():
    redis = FakeRedis()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    breaker = _make_breaker(redis, threshold=2)
    client = SlikClient(redis, http_client=_httpx_mock_client(handler), breaker=breaker)

    with pytest.raises(UpstreamSlikUnavailableException):
        await client.fetch_realtime_with_cache("nik1", "h" * 64)
    with pytest.raises(UpstreamSlikUnavailableException):
        await client.fetch_realtime_with_cache("nik2", "i" * 64)

    assert await breaker.current_state() is CircuitState.OPEN

    # Third call -> circuit short-circuits without touching upstream.
    with pytest.raises(CircuitBreakerOpenException):
        await client.fetch_realtime_with_cache("nik3", "j" * 64)


@pytest.mark.asyncio
async def test_upstream_timeout_maps_to_unavailable():
    redis = FakeRedis()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated", request=request)

    breaker = _make_breaker(redis, threshold=10)
    client = SlikClient(redis, http_client=_httpx_mock_client(handler), breaker=breaker)
    with pytest.raises(UpstreamSlikUnavailableException) as exc:
        await client.fetch_realtime_with_cache("nik1", "k" * 64)
    assert exc.value.details["reason"] == "timeout"


@pytest.mark.asyncio
async def test_malformed_json_treated_as_unavailable():
    redis = FakeRedis()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    breaker = _make_breaker(redis, threshold=10)
    client = SlikClient(redis, http_client=_httpx_mock_client(handler), breaker=breaker)
    with pytest.raises(UpstreamSlikUnavailableException) as exc:
        await client.fetch_realtime_with_cache("nik1", "l" * 64)
    assert exc.value.details["reason"] == "malformed_json"


@pytest.mark.asyncio
async def test_cache_corrupt_falls_through_to_upstream():
    redis = FakeRedis()
    nik_hash = "m" * 64
    await redis.set(f"slik:{nik_hash}", "{not valid json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE_SLIK_PAYLOAD)

    breaker = _make_breaker(redis)
    client = SlikClient(redis, http_client=_httpx_mock_client(handler), breaker=breaker)
    result = await client.fetch_realtime_with_cache("nik", nik_hash)
    assert result == SAMPLE_SLIK_PAYLOAD


# ---------------------------------------------------------------------------
# Constants sanity
# ---------------------------------------------------------------------------


def test_slik_cache_ttl_matches_spec():
    assert SLIK_CACHE_TTL_SECONDS == 86_400
