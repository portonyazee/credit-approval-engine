"""Character dimension builder (5C).

Spec section 3.5 - character features depend on credit-bureau (SLIK) data
plus the long-term aggregates stored in ``applicant_history``. Thin-file
applicants get the sibling :func:`build_empty_character_features` instead;
all values become ``None`` so LightGBM's native NaN handling kicks in.
"""
from __future__ import annotations

from typing import Any

from cae.features.store import ApplicantHistoryRow, SLIKHistoricalSummary


def build_empty_character_features() -> dict[str, Any]:
    """All character fields ``None`` -> mapped to NaN in the LightGBM input."""
    return {
        "credit_history_score": None,
        "payment_behavior_index": None,
        "on_time_payment_ratio_12m": None,
        "worst_dpd_12m": None,
        "active_facilities_count": None,
        "slik_kolektibilitas": None,
    }


def build_character_features(
    slik_data: dict[str, Any] | None,
    historical_summary: SLIKHistoricalSummary | None,
    history: ApplicantHistoryRow | None,
) -> dict[str, Any]:
    """Compute character features from real-time SLIK + historical aggregates."""
    realtime_facilities = (slik_data or {}).get("fasilitas") or []

    # Realtime SLIK has higher fidelity; fall back to historical summary if
    # the upstream call was unavailable but a stored snapshot exists.
    if realtime_facilities:
        kols = [int(f.get("kolektibilitas", 0) or 0) for f in realtime_facilities]
        worst = max(kols)
        active = len(realtime_facilities)
    elif historical_summary and historical_summary.facilities_count:
        worst = historical_summary.worst_kolektibilitas or 0
        active = historical_summary.facilities_count or 0
    else:
        worst = 0
        active = 0

    # Worst DPD comes from applicant_history (only place it lives today).
    worst_dpd = int(history.average_dpd_3m * 1.5) if history else 0
    on_time_ratio = (
        max(0.0, 1.0 - (history.average_dpd_3m / 30.0)) if history else 1.0
    )

    # Convert kolektibilitas (1-5, 1 best) into a 300-850 score band.
    # 1 -> 800, 2 -> 700, 3 -> 600, 4 -> 500, 5 -> 350.
    kol_to_score = {1: 800, 2: 700, 3: 600, 4: 500, 5: 350}
    credit_score = kol_to_score.get(worst, 750)

    payment_behavior = round(0.6 + 0.4 * on_time_ratio, 4) if history else 1.0

    return {
        "credit_history_score": credit_score,
        "payment_behavior_index": payment_behavior,
        "on_time_payment_ratio_12m": round(on_time_ratio, 4),
        "worst_dpd_12m": worst_dpd,
        "active_facilities_count": active,
        "slik_kolektibilitas": worst,
    }
