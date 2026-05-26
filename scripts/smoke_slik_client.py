"""SLIK client smoke test against the live Redis container.

Demonstrates:
* Cache hit avoids upstream calls.
* Cache miss + upstream success populates Redis with 24h TTL.
* Threshold failures flip the circuit breaker to OPEN; subsequent calls
  short-circuit without touching upstream or cache.

Run from approval-system root::

    python scripts/smoke_slik_client.py
"""
from __future__ import annotations

import asyncio
import json

import httpx
from redis.asyncio import Redis as AsyncRedis

from cae.core.config import get_settings
from cae.core.exceptions import (
    CircuitBreakerOpenException,
    UpstreamSlikUnavailableException,
)
from cae.integrations.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
)
from cae.integrations.slik_client import SlikClient


SAMPLE_PAYLOAD = {
    "fasilitas": [
        {"kolektibilitas": 1, "nama_pelapor": "Bank Mandiri"},
        {"kolektibilitas": 2, "nama_pelapor": "Bank BCA"},
    ],
    "extracted_at": "2026-05-26T07:00:00Z",
}


def _ok_handler(req: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=SAMPLE_PAYLOAD)


def _err_handler(req: httpx.Request) -> httpx.Response:
    return httpx.Response(503, json={"detail": "service unavailable"})


def _mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://slik.test",
        timeout=2.0,
    )


async def _section(title: str) -> None:
    print(f"\n=== {title} ===")


async def main() -> None:
    settings = get_settings()
    redis = AsyncRedis.from_url(settings.redis_url.get_secret_value(), decode_responses=False)

    nik_hash = "smoke" + ("a" * 59)  # 64-char synthetic hash
    breaker_cfg = CircuitBreakerConfig(
        name="slik", failure_threshold=2, recovery_timeout_seconds=60
    )
    breaker = CircuitBreaker(redis, breaker_cfg)

    # Clean previous run
    await redis.delete(
        f"slik:{nik_hash}",
        f"circuit:{breaker_cfg.name}",
        f"circuit:{breaker_cfg.name}:failures",
    )

    # --- 1. Cache miss -> upstream success -> Redis primed -------------
    await _section("Cache miss + upstream OK")
    async with SlikClient(
        redis,
        http_client=_mock_client(_ok_handler),
        breaker=breaker,
    ) as client:
        payload = await client.fetch_realtime_with_cache(
            nik="3171012345670099", nik_hash=nik_hash
        )
    print(f"  upstream returned {len(payload['fasilitas'])} fasilitas")
    cached = await redis.get(f"slik:{nik_hash}")
    print(f"  cache primed bytes: {len(cached) if cached else 0}")
    print(f"  cache TTL seconds: {await redis.ttl(f'slik:{nik_hash}')}")

    # --- 2. Cache hit -> no upstream call ------------------------------
    await _section("Cache hit (no upstream call should happen)")
    async with SlikClient(
        redis,
        http_client=_mock_client(
            lambda req: httpx.Response(500, json={"poison": "pill"})
        ),
        breaker=breaker,
    ) as client:
        payload2 = await client.fetch_realtime_with_cache(
            nik="3171012345670099", nik_hash=nik_hash
        )
    print(f"  cache hit returned {len(payload2['fasilitas'])} fasilitas")
    print(f"  upstream poison handler not invoked (proves cache short-circuit)")

    # --- 3. Trigger circuit breaker -----------------------------------
    await _section("Trigger circuit breaker via threshold failures")
    new_hash_a = "fail" + ("b" * 60)
    new_hash_b = "fail" + ("c" * 60)
    new_hash_c = "fail" + ("d" * 60)
    for h in (new_hash_a, new_hash_b, new_hash_c):
        await redis.delete(f"slik:{h}")

    async with SlikClient(
        redis,
        http_client=_mock_client(_err_handler),
        breaker=breaker,
    ) as client:
        for nik_h in (new_hash_a, new_hash_b):
            try:
                await client.fetch_realtime_with_cache(nik="3171", nik_hash=nik_h)
            except UpstreamSlikUnavailableException as exc:
                print(f"  upstream call failed as expected: {exc.details.get('reason')}")
        state = await breaker.current_state()
        print(f"  breaker state after 2 failures: {state.value}")

        try:
            await client.fetch_realtime_with_cache(nik="3171", nik_hash=new_hash_c)
        except CircuitBreakerOpenException as exc:
            print(f"  third call short-circuited: {exc.code} ({exc.details.get('state')})")

    # --- 4. Manual reset --------------------------------------------------
    await _section("Reset breaker")
    await breaker.reset()
    print(f"  breaker state after reset: {(await breaker.current_state()).value}")

    # --- Cleanup ---------------------------------------------------------
    await redis.delete(
        f"slik:{nik_hash}",
        f"slik:{new_hash_a}",
        f"slik:{new_hash_b}",
        f"slik:{new_hash_c}",
        f"circuit:{breaker_cfg.name}",
        f"circuit:{breaker_cfg.name}:failures",
    )
    await redis.aclose()
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
