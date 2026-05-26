"""Capital dimension builder (5C).

Spec section 3.5 - capital features measure the applicant's own equity
contribution and net-worth proxy.
"""
from __future__ import annotations

from typing import Any

from cae.features.encodings import HOME_OWNERSHIP_SCORE, MARITAL_STATUS_BONUS
from cae.schemas.credit import CreditApplyRequest


def build_capital_features(request: CreditApplyRequest) -> dict[str, Any]:
    dp_amount = float(request.kredit.dp_amount)
    dp_ratio = float(request.dp_ratio)

    home_score = HOME_OWNERSHIP_SCORE.get(
        request.applicant.status_kepemilikan_rumah, 0.30
    )

    # MVP net-worth proxy: 12 months of disposable income + DP amount,
    # scaled by home ownership bonus and marital status bonus.
    annual_disposable = float(request.disposable_income) * 12
    marital_bonus = MARITAL_STATUS_BONUS.get(request.applicant.status_perkawinan, 0.0)
    net_worth = (annual_disposable + dp_amount) * (home_score + 1 + marital_bonus)

    return {
        "dp_ratio": round(dp_ratio, 4),
        "dp_amount": round(dp_amount, 2),
        "net_worth_proxy": round(net_worth, 2),
        "home_ownership_score": round(home_score, 4),
    }
