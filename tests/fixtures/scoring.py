"""Helpers for scoring tests: build a real FeatureVector from the baseline."""
from __future__ import annotations

from datetime import datetime, timezone

from cae.features.builders import BuilderContext, build_feature_vector
from cae.features.store import (
    ApplicantHistoryRow,
    SLIKHistoricalSummary,
    VehicleMarketValueRow,
)
from tests.fixtures.credit import make_credit_apply_request


class _FakeStoreFull:
    async def get_applicant_payment_history(self, nik_hash: str):
        return ApplicantHistoryRow(
            nik_hash=nik_hash,
            total_active_contracts=2,
            historical_bad_contracts_count=0,
            average_dpd_3m=2.0,
            last_updated_at=datetime.now(tz=timezone.utc),
        )

    async def get_vehicle_value(self, vehicle_type, brand, model, year):
        return VehicleMarketValueRow(
            vehicle_type=vehicle_type,
            brand=brand,
            model=model,
            year=year,
            estimated_market_value=215_000_000.0,
            updated_at=datetime.now(tz=timezone.utc),
        )

    async def get_historical_slik_summary(self, nik_hash: str):
        return SLIKHistoricalSummary(
            nik_hash=nik_hash,
            snapshot_extracted_at=datetime.now(tz=timezone.utc),
            facilities_count=2,
            worst_kolektibilitas=2,
            avg_kolektibilitas=1.5,
        )


class _FakeStoreThin:
    async def get_applicant_payment_history(self, nik_hash: str):
        return None

    async def get_vehicle_value(self, vehicle_type, brand, model, year):
        return None

    async def get_historical_slik_summary(self, nik_hash: str):
        return None


async def make_full_file_vector(**kwargs):
    request = make_credit_apply_request(**kwargs)
    realtime = {
        "fasilitas": [
            {"kolektibilitas": 1, "nama_pelapor": "Bank A"},
            {"kolektibilitas": 2, "nama_pelapor": "Bank B"},
        ]
    }
    return await build_feature_vector(
        request,
        realtime,
        BuilderContext(store=_FakeStoreFull(), nik_hash="a" * 64),  # type: ignore[arg-type]
    )


async def make_thin_file_vector(**kwargs):
    request = make_credit_apply_request(**kwargs)
    return await build_feature_vector(
        request,
        None,
        BuilderContext(store=_FakeStoreThin(), nik_hash="b" * 64),  # type: ignore[arg-type]
    )
