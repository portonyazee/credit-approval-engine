"""Seed minimal dev data: API key + sample vehicle reference rows.

Run from approval-system root::

    python scripts/seed_dev_data.py

Idempotent: re-running the script doesn't duplicate rows. The generated
API key is printed once to stdout - copy it into your client config.
"""
from __future__ import annotations

import asyncio
import sys
from decimal import Decimal
from pathlib import Path

# Make `cae` importable when invoked as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from cae.core.security import generate_api_key, hash_api_key  # noqa: E402
from cae.persistence.db import (  # noqa: E402
    app_session_scope,
    dispose_engines,
    features_session_scope,
    init_engines,
)
from cae.persistence.models import APIKey, VehicleMarketValue  # noqa: E402

CLIENT_ID = "los_dev_client"
API_KEY_OUTPUT_FILE = Path(__file__).resolve().parents[1] / "scripts" / ".dev-api-key"


VEHICLE_SEEDS = [
    ("MOBIL", "TOYOTA", "AVANZA 1.3 G AT", 2023, Decimal("215000000")),
    ("MOBIL", "TOYOTA", "AVANZA 1.3 G MT", 2023, Decimal("205000000")),
    ("MOBIL", "TOYOTA", "AVANZA 1.5 G AT", 2024, Decimal("245000000")),
    ("MOBIL", "HONDA", "BRIO E CVT", 2023, Decimal("180000000")),
    ("MOBIL", "DAIHATSU", "AYLA X MT", 2024, Decimal("145000000")),
    ("MOTOR", "HONDA", "VARIO 125", 2024, Decimal("28000000")),
    ("MOTOR", "YAMAHA", "NMAX 155", 2024, Decimal("33500000")),
]


async def seed() -> None:
    init_engines()

    raw_key: str | None = None

    async with app_session_scope() as s:
        async with s.begin():
            existing = (
                await s.execute(
                    select(APIKey).where(APIKey.client_id == CLIENT_ID)
                )
            ).scalar_one_or_none()

            if existing is None:
                raw_key = generate_api_key()
                s.add(
                    APIKey(
                        client_id=CLIENT_ID,
                        key_hash=hash_api_key(raw_key),
                        scopes=[
                            "credit:apply",
                            "audit:read",
                            "review:queue",
                            "review:decide",
                        ],
                        rate_limit_per_minute=200,
                        is_active=True,
                    )
                )
                print(f"  Created API key for client_id={CLIENT_ID}")
            else:
                print(
                    f"  API key for client_id={CLIENT_ID} already exists "
                    "(no new key generated)"
                )

    if raw_key is not None:
        API_KEY_OUTPUT_FILE.write_text(raw_key, encoding="utf-8")
        print(f"  API key written to {API_KEY_OUTPUT_FILE}")
        print(f"  USE THIS HEADER: X-API-Key: {raw_key}")

    inserted = 0
    skipped = 0
    async with features_session_scope() as fs:
        async with fs.begin():
            for vtype, brand, model, year, value in VEHICLE_SEEDS:
                exists = (
                    await fs.execute(
                        select(VehicleMarketValue.id).where(
                            VehicleMarketValue.vehicle_type == vtype,
                            VehicleMarketValue.brand == brand,
                            VehicleMarketValue.model == model,
                            VehicleMarketValue.year == year,
                        )
                    )
                ).scalar_one_or_none()
                if exists is None:
                    fs.add(
                        VehicleMarketValue(
                            vehicle_type=vtype,
                            brand=brand,
                            model=model,
                            year=year,
                            estimated_market_value=value,
                        )
                    )
                    inserted += 1
                else:
                    skipped += 1
    print(f"  Vehicle reference rows: inserted={inserted}, skipped={skipped}")

    await dispose_engines()
    print("Done.")


if __name__ == "__main__":
    asyncio.run(seed())
