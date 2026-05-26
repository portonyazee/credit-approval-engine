"""Feature store interface.

Spec reference:
* tech-spec.md section 2.3 (cae_features tables)
* tech-spec.md section 2.4 (Redis ``feature:{nik_hash}`` cache)
* tech-spec.md section 3.5 (parallel I/O via asyncio.gather)

The store unifies three sources behind a single dependency:
* Redis hot cache for the most recent feature vector (5 min TTL).
* PostgreSQL ``cae_features.applicant_history`` for aggregated payment
  history.
* PostgreSQL ``cae_features.vehicle_market_value`` for collateral valuation.

Builders consume this interface via :class:`BuilderContext`, never the raw
SQLAlchemy session, so the dependency surface is testable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cae.core.logging import get_logger
from cae.persistence.models import ApplicantHistory, SLIKSnapshot, VehicleMarketValue

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# DTOs returned by the store
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ApplicantHistoryRow:
    nik_hash: str
    total_active_contracts: int
    historical_bad_contracts_count: int
    average_dpd_3m: float
    last_updated_at: datetime


@dataclass(frozen=True, slots=True)
class VehicleMarketValueRow:
    vehicle_type: str
    brand: str
    model: str
    year: int
    estimated_market_value: float
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class SLIKHistoricalSummary:
    """Aggregated SLIK metrics derived from historical snapshots.

    Today this is computed on-demand from the latest ``slik_snapshots`` row,
    but the dataclass leaves room for the trainer to write pre-computed
    rollups in Phase 2 without breaking the builders' contract.
    """

    nik_hash: str
    snapshot_extracted_at: datetime | None
    facilities_count: int | None
    worst_kolektibilitas: int | None
    avg_kolektibilitas: float | None


# ---------------------------------------------------------------------------
# Cache protocol (kept generic so tests can swap in a fake)
# ---------------------------------------------------------------------------


class FeatureCache(Protocol):
    async def get(self, key: str) -> bytes | None: ...
    async def set(self, key: str, value: str, *, ex: int | None = None) -> Any: ...


# ---------------------------------------------------------------------------
# Feature store
# ---------------------------------------------------------------------------


FEATURE_VECTOR_CACHE_TTL_SECONDS = 300   # spec 2.4


class FeatureStore:
    """Async accessor for the cae_features schema + Redis hot cache."""

    def __init__(self, features_db: AsyncSession, cache: FeatureCache) -> None:
        self._db = features_db
        self._cache = cache

    # ------------------------------------------------------------------
    # Cached feature vector helpers
    # ------------------------------------------------------------------

    async def get_cached_feature_vector(self, nik_hash: str) -> dict[str, Any] | None:
        raw = await self._cache.get(f"feature:{nik_hash}")
        if raw is None:
            return None
        try:
            return json.loads(raw if isinstance(raw, (str, bytes)) else str(raw))
        except json.JSONDecodeError:
            logger.warning("feature_cache_corrupt", nik_hash_short=nik_hash[:8])
            return None

    async def set_cached_feature_vector(
        self, nik_hash: str, payload: dict[str, Any]
    ) -> None:
        await self._cache.set(
            f"feature:{nik_hash}",
            json.dumps(payload, default=_json_default),
            ex=FEATURE_VECTOR_CACHE_TTL_SECONDS,
        )

    # ------------------------------------------------------------------
    # Postgres lookups
    # ------------------------------------------------------------------

    async def get_applicant_payment_history(
        self, nik_hash: str
    ) -> ApplicantHistoryRow | None:
        result = await self._db.execute(
            select(ApplicantHistory).where(ApplicantHistory.nik_hash == nik_hash)
        )
        row = result.scalar_one_or_none()
        if row is None:
            return None
        return ApplicantHistoryRow(
            nik_hash=row.nik_hash,
            total_active_contracts=row.total_active_contracts,
            historical_bad_contracts_count=row.historical_bad_contracts_count,
            average_dpd_3m=float(row.average_dpd_3m),
            last_updated_at=row.last_updated_at,
        )

    async def get_vehicle_value(
        self, vehicle_type: str, brand: str, model: str, year: int
    ) -> VehicleMarketValueRow | None:
        result = await self._db.execute(
            select(VehicleMarketValue).where(
                VehicleMarketValue.vehicle_type == vehicle_type,
                VehicleMarketValue.brand == brand,
                VehicleMarketValue.model == model,
                VehicleMarketValue.year == year,
            )
        )
        row = result.scalar_one_or_none()
        if row is None:
            return None
        return VehicleMarketValueRow(
            vehicle_type=row.vehicle_type,
            brand=row.brand,
            model=row.model,
            year=row.year,
            estimated_market_value=float(row.estimated_market_value),
            updated_at=row.updated_at,
        )

    async def get_historical_slik_summary(
        self, nik_hash: str
    ) -> SLIKHistoricalSummary | None:
        result = await self._db.execute(
            select(SLIKSnapshot.raw_slik_data, SLIKSnapshot.extracted_at)
            .where(SLIKSnapshot.nik_hash == nik_hash)
            .order_by(SLIKSnapshot.extracted_at.desc())
            .limit(1)
        )
        row = result.first()
        if row is None:
            return SLIKHistoricalSummary(
                nik_hash=nik_hash,
                snapshot_extracted_at=None,
                facilities_count=None,
                worst_kolektibilitas=None,
                avg_kolektibilitas=None,
            )

        snapshot, extracted_at = row
        return _summarise_slik(nik_hash, snapshot or {}, extracted_at)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _summarise_slik(
    nik_hash: str, payload: dict[str, Any], extracted_at: datetime
) -> SLIKHistoricalSummary:
    facilities = payload.get("fasilitas") or []
    if not facilities:
        return SLIKHistoricalSummary(
            nik_hash=nik_hash,
            snapshot_extracted_at=extracted_at,
            facilities_count=0,
            worst_kolektibilitas=0,
            avg_kolektibilitas=0.0,
        )

    kols = [int(f.get("kolektibilitas", 0) or 0) for f in facilities]
    worst = max(kols)
    avg = sum(kols) / len(kols)
    return SLIKHistoricalSummary(
        nik_hash=nik_hash,
        snapshot_extracted_at=extracted_at,
        facilities_count=len(facilities),
        worst_kolektibilitas=worst,
        avg_kolektibilitas=avg,
    )


def _json_default(value: Any) -> Any:
    """JSON serialiser for objects that ``json.dumps`` can't handle natively."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


__all__ = [
    "ApplicantHistoryRow",
    "FEATURE_VECTOR_CACHE_TTL_SECONDS",
    "FeatureCache",
    "FeatureStore",
    "SLIKHistoricalSummary",
    "VehicleMarketValueRow",
]
