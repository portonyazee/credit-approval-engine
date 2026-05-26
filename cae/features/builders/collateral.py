"""Collateral dimension builder (5C).

Spec section 3.5 - collateral features describe the financed asset and
the loan-to-value relationship.
"""
from __future__ import annotations

from datetime import date
from typing import Any

from cae.features.encodings import vehicle_age_score, vehicle_depreciation_rate
from cae.features.store import VehicleMarketValueRow
from cae.schemas.credit import CreditApplyRequest


def build_collateral_features(
    request: CreditApplyRequest,
    market_value: VehicleMarketValueRow | None,
    today: date | None = None,
) -> dict[str, Any]:
    today = today or date.today()
    age_years = max(0, today.year - request.kendaraan.tahun)

    # Fall back to the LOS-supplied harga when reference table is missing
    # (cold start). Logged in the audit trail by the orchestrator.
    market_estimate = (
        market_value.estimated_market_value
        if market_value is not None
        else float(request.kendaraan.harga)
    )

    return {
        "ltv_ratio": round(float(request.ltv_ratio), 4),
        "vehicle_age_years": age_years,
        "vehicle_age_score": round(vehicle_age_score(age_years), 4),
        "vehicle_depreciation_rate": round(vehicle_depreciation_rate(age_years), 4),
        "vehicle_market_value": round(market_estimate, 2),
    }
