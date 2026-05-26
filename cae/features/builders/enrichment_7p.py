"""7P enrichment block (spec 3.5)."""
from __future__ import annotations

from typing import Any

from cae.features.encodings import PURPOSE_ENCODING
from cae.schemas.credit import CreditApplyRequest


def build_7p_enrichment_features(request: CreditApplyRequest) -> dict[str, Any]:
    purpose_enc = PURPOSE_ENCODING.get(request.kredit.tujuan_pembiayaan, 0)

    # Income growth heuristic: tenure-driven proxy capped at 0.20 per annum.
    tenure_years = request.finansial.lama_kerja_bulan / 12
    prospect_growth = round(min(0.20, 0.02 + 0.015 * tenure_years), 4)

    # Asuransi tambahan adalah produk add-on yang belum ada di payload MVP;
    # default neutral 0.50 sampai LOS mengirim flag asuransi.
    protection_score = 0.50

    return {
        "personality_dependents_count": request.applicant.tanggungan,
        "purpose_encoded": purpose_enc,
        "prospect_income_growth": prospect_growth,
        "protection_insurance_score": protection_score,
    }
