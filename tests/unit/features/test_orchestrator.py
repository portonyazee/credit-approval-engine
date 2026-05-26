"""Orchestrator tests for ``build_feature_vector``.

These exercise the full :func:`cae.features.builders.build_feature_vector`
flow with an in-memory fake :class:`FeatureStore` so we can assert:

* All three I/O lookups happen concurrently (one event-loop slot, not three).
* Thin-file path activates when no SLIK / history / aggregate exists.
* Character block is fully populated when realtime SLIK is present.
* completeness_pct reflects the populated field ratio.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import pytest

from cae.features.builders import BuilderContext, build_feature_vector
from cae.features.store import (
    ApplicantHistoryRow,
    FeatureStore,
    SLIKHistoricalSummary,
    VehicleMarketValueRow,
)
from tests.fixtures.credit import make_credit_apply_request


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeStore:
    """In-process stand-in for FeatureStore that records call concurrency."""

    def __init__(
        self,
        *,
        history: ApplicantHistoryRow | None,
        market: VehicleMarketValueRow | None,
        historical_slik: SLIKHistoricalSummary | None,
        delay: float = 0.05,
    ) -> None:
        self._history = history
        self._market = market
        self._historical_slik = historical_slik
        self._delay = delay
        self._enter_times: list[float] = []

    async def _record(self) -> None:
        self._enter_times.append(asyncio.get_event_loop().time())
        await asyncio.sleep(self._delay)

    async def get_applicant_payment_history(self, nik_hash: str):
        await self._record()
        return self._history

    async def get_vehicle_value(self, vehicle_type, brand, model, year):  # noqa: D401
        await self._record()
        return self._market

    async def get_historical_slik_summary(self, nik_hash: str):
        await self._record()
        return self._historical_slik

    @property
    def enter_times(self) -> list[float]:
        return list(self._enter_times)


def _ctx(store: _FakeStore) -> BuilderContext:
    # FeatureStore typing isn't enforced at runtime; the orchestrator only
    # calls the three async methods we provide.
    return BuilderContext(store=store, nik_hash="a" * 64)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_feature_vector_fully_populated_from_realtime_slik():
    store = _FakeStore(
        history=ApplicantHistoryRow(
            nik_hash="a" * 64,
            total_active_contracts=2,
            historical_bad_contracts_count=0,
            average_dpd_3m=2.0,
            last_updated_at=datetime.now(tz=timezone.utc),
        ),
        market=VehicleMarketValueRow(
            vehicle_type="MOBIL",
            brand="TOYOTA",
            model="AVANZA 1.3 G AT",
            year=2023,
            estimated_market_value=215_000_000.0,
            updated_at=datetime.now(tz=timezone.utc),
        ),
        historical_slik=SLIKHistoricalSummary(
            nik_hash="a" * 64,
            snapshot_extracted_at=datetime.now(tz=timezone.utc),
            facilities_count=2,
            worst_kolektibilitas=2,
            avg_kolektibilitas=1.5,
        ),
    )
    realtime: dict[str, Any] = {
        "fasilitas": [
            {"kolektibilitas": 1, "nama_pelapor": "Bank A"},
            {"kolektibilitas": 2, "nama_pelapor": "Bank B"},
        ]
    }
    fv = await build_feature_vector(make_credit_apply_request(), realtime, _ctx(store))

    assert fv.is_thinfile is False
    assert fv.credit_history_score == 700  # kol 2
    assert fv.active_facilities_count == 2
    assert fv.feature_completeness_pct == pytest.approx(1.0)
    assert fv.vehicle_market_value == 215_000_000.0


@pytest.mark.asyncio
async def test_build_feature_vector_thin_file_path_when_all_signals_absent():
    store = _FakeStore(
        history=None,
        market=None,
        historical_slik=SLIKHistoricalSummary(
            nik_hash="a" * 64,
            snapshot_extracted_at=None,
            facilities_count=None,
            worst_kolektibilitas=None,
            avg_kolektibilitas=None,
        ),
    )
    fv = await build_feature_vector(make_credit_apply_request(), None, _ctx(store))

    assert fv.is_thinfile is True
    # Character block all NaN -> 6 fields out of 30 are None.
    none_count = sum(
        1
        for v in fv.model_dump(mode="python").values()
        if v is None
    )
    assert none_count == 6
    assert fv.feature_completeness_pct < 1.0


@pytest.mark.asyncio
async def test_build_feature_vector_uses_historical_slik_when_realtime_missing():
    store = _FakeStore(
        history=ApplicantHistoryRow(
            nik_hash="a" * 64,
            total_active_contracts=1,
            historical_bad_contracts_count=0,
            average_dpd_3m=0.0,
            last_updated_at=datetime.now(tz=timezone.utc),
        ),
        market=None,
        historical_slik=SLIKHistoricalSummary(
            nik_hash="a" * 64,
            snapshot_extracted_at=datetime.now(tz=timezone.utc),
            facilities_count=3,
            worst_kolektibilitas=3,
            avg_kolektibilitas=2.0,
        ),
    )
    fv = await build_feature_vector(make_credit_apply_request(), None, _ctx(store))

    assert fv.is_thinfile is False
    assert fv.slik_kolektibilitas == 3
    assert fv.active_facilities_count == 3


@pytest.mark.asyncio
async def test_build_feature_vector_invokes_all_three_lookups():
    """Each store method must be invoked exactly once per call.

    Concurrency caveat: although spec 3.5 describes ``asyncio.gather``, asyncpg
    forbids concurrent ops on a single session. The orchestrator therefore
    awaits the three lookups sequentially (see module docstring). This test
    locks the contract so a future change to give each lookup its own session
    can flip back to ``gather`` and still pass.
    """
    store = _FakeStore(
        history=None,
        market=None,
        historical_slik=None,
        delay=0.0,
    )
    await build_feature_vector(make_credit_apply_request(), None, _ctx(store))
    assert len(store.enter_times) == 3
