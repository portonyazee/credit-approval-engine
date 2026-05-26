"""Condition dimension builder (5C).

Spec section 3.5 - condition features capture macro/regional risk.
"""
from __future__ import annotations

from typing import Any

from cae.features.encodings import (
    ECONOMIC_SEGMENT_INDEX_BY_PROVINCE,
    EMPLOYMENT_STABILITY_SCORE,
    EMPLOYMENT_TYPE_ENCODING,
    GEOGRAPHIC_RISK_BY_KODE_POS_PREFIX,
    INDUSTRY_RISK_SCORE,
)
from cae.schemas.credit import CreditApplyRequest


def build_condition_features(request: CreditApplyRequest) -> dict[str, Any]:
    pekerjaan = request.finansial.jenis_pekerjaan
    employment_score = EMPLOYMENT_STABILITY_SCORE.get(pekerjaan, 0.50)
    industry_risk = INDUSTRY_RISK_SCORE.get(pekerjaan, 0.50)
    employment_type_enc = EMPLOYMENT_TYPE_ENCODING.get(pekerjaan, 1)

    province = request.applicant.alamat.provinsi
    economic_index = ECONOMIC_SEGMENT_INDEX_BY_PROVINCE.get(province, 0.50)

    kode_pos = request.applicant.alamat.kode_pos or "00000"
    geo_risk = GEOGRAPHIC_RISK_BY_KODE_POS_PREFIX.get(kode_pos[:2], 0.50)

    return {
        "employment_stability_score": round(employment_score, 4),
        "employment_type_encoded": employment_type_enc,
        "tenure_months": request.kredit.tenor_bulan,
        "economic_segment_index": round(economic_index, 4),
        "geographic_risk_score": round(geo_risk, 4),
        "industry_risk_score": round(industry_risk, 4),
    }
