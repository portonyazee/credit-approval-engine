"""Persistence layer smoke test - run from approval-system root."""
import asyncio
import sys

from sqlalchemy import select, text

from cae.core.security import generate_api_key, hash_api_key
from cae.persistence.db import (
    app_session_scope,
    dispose_engines,
    features_session_scope,
    init_engines,
)
from cae.persistence.models import APIKey, VehicleMarketValue


async def main() -> None:
    init_engines()

    raw = generate_api_key()
    async with app_session_scope() as s:
        async with s.begin():
            s.add(
                APIKey(
                    client_id="los_smoke_test",
                    key_hash=hash_api_key(raw),
                    scopes=["credit:apply", "audit:read"],
                    rate_limit_per_minute=100,
                )
            )
        row = (
            await s.execute(
                select(APIKey).where(APIKey.client_id == "los_smoke_test")
            )
        ).scalar_one()
        print(f"step1 cae_app insert OK: client_id={row.client_id}")

    async with features_session_scope() as s:
        async with s.begin():
            s.add(
                VehicleMarketValue(
                    vehicle_type="MOBIL",
                    brand="TOYOTA",
                    model="AVANZA_1.3_G",
                    year=2023,
                    estimated_market_value=210_000_000.00,
                )
            )
        rows = (await s.execute(select(VehicleMarketValue))).scalars().all()
        print(f"step2 cae_features insert OK: rows={len(rows)}")

    async with app_session_scope() as s:
        async with s.begin():
            await s.execute(
                text(
                    "INSERT INTO applications "
                    "(id, reference_id, nik_hash, nik_last4, payload, client_id, status) "
                    "VALUES (gen_random_uuid(), 'CAE-ASYNC-1', :h, '0001', "
                    "'{}'::jsonb, 'test', 'processing')"
                ),
                {"h": "a" * 64},
            )
            await s.execute(
                text(
                    "INSERT INTO audit_events (application_id, event_type, event_data, actor) "
                    "SELECT id, 'request_received', '{}'::jsonb, 'system' "
                    "FROM applications WHERE reference_id = 'CAE-ASYNC-1'"
                )
            )

    blocked = False
    try:
        async with app_session_scope() as s:
            async with s.begin():
                await s.execute(
                    text(
                        "UPDATE audit_events SET event_type = 'request_received' "
                        "WHERE event_type = 'request_received'"
                    )
                )
    except Exception as exc:  # noqa: BLE001
        blocked = "append-only" in str(exc)
    print(f"step3 trigger blocks UPDATE: {blocked}")

    async with app_session_scope() as s:
        async with s.begin():
            ids = (
                await s.execute(
                    text(
                        "SELECT id FROM applications "
                        "WHERE reference_id = 'CAE-ASYNC-1'"
                    )
                )
            ).scalars().all()

    if ids:
        async with app_session_scope() as s:
            async with s.begin():
                await s.execute(text("SET LOCAL ROLE cae_admin"))
                await s.execute(
                    text(
                        "DELETE FROM audit_events WHERE application_id = ANY(:ids)"
                    ),
                    {"ids": ids},
                )

    async with app_session_scope() as s:
        async with s.begin():
            await s.execute(
                text("DELETE FROM applications WHERE reference_id = 'CAE-ASYNC-1'")
            )
            await s.execute(
                text("DELETE FROM api_keys WHERE client_id = 'los_smoke_test'")
            )
    async with features_session_scope() as s:
        async with s.begin():
            await s.execute(
                text(
                    "DELETE FROM vehicle_market_value "
                    "WHERE brand = 'TOYOTA' AND model = 'AVANZA_1.3_G'"
                )
            )

    await dispose_engines()
    print("step4 cleanup OK")
    sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(main())
