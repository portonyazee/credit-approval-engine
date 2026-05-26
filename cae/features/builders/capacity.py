"""Capacity dimension builder (5C).

Spec section 3.5 - capacity features measure ability to repay.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from cae.features.encodings import EMPLOYMENT_STABILITY_SCORE
from cae.schemas.credit import CreditApplyRequest

# Same multiplier the rule engine uses for pre-screen DTI estimation.
INSTALLMENT_MULTIPLIER = Decimal("1.4")


def build_capacity_features(request: CreditApplyRequest) -> dict[str, Any]:
    """Compute capacity (Capacity-of-payment) feature block."""
    income = float(request.total_income)
    disposable = float(request.disposable_income)

    # Estimasi cicilan baru selaras dengan formula R04.
    tenor = max(1, request.kredit.tenor_bulan)
    new_installment = float(
        (request.loan_principal / Decimal(tenor)) * INSTALLMENT_MULTIPLIER
    )

    total_obligations = float(request.finansial.cicilan_lain_bulanan) + new_installment
    dti = total_obligations / income if income > 0 else 0.0

    income_to_installment = (
        income / new_installment if new_installment > 0 else float("inf")
    )

    # Stability is a blend of job-type score and tenure floor at 24 months.
    base_stability = EMPLOYMENT_STABILITY_SCORE.get(
        request.finansial.jenis_pekerjaan, 0.50
    )
    tenure_factor = min(1.0, request.finansial.lama_kerja_bulan / 24.0)
    income_stability = round(base_stability * (0.6 + 0.4 * tenure_factor), 4)

    return {
        "dti_ratio": round(dti, 4),
        "disposable_income": round(disposable, 2),
        "income_stability_score": income_stability,
        "monthly_installment_amount": round(new_installment, 2),
        "income_to_installment_ratio": round(income_to_installment, 4),
    }
