"""R05 - Loan-to-Value Maximum Bound.

Spec section 3.4 (R05):
* Mobil/motor BARU: LTV maksimal 0.85 (DP minimal 15%).
* Mobil/motor BEKAS: LTV maksimal 0.80 (DP minimal 20%).
"""
from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

from cae.rules.contracts import RuleContext, RuleEvalResult
from cae.schemas.credit import CreditApplyRequest


class LtvBoundsEvaluator:
    rule_id = "R05"
    reason_id = "LTV_EXCEEDED"

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult:
        start = time.perf_counter()
        max_ltv_baru = Decimal(str(params.get("max_ltv_baru", 0.85)))
        max_ltv_bekas = Decimal(str(params.get("max_ltv_bekas", 0.80)))

        kondisi = request.kendaraan.kondisi
        max_ltv = max_ltv_baru if kondisi == "BARU" else max_ltv_bekas
        ltv = request.ltv_ratio

        details: dict[str, Any] = {
            "kondisi": kondisi,
            "harga_unit": str(request.kendaraan.harga),
            "dp_amount": str(request.kredit.dp_amount),
            "loan_principal": str(request.loan_principal),
            "ltv_ratio": str(ltv),
            "max_ltv_allowed": str(max_ltv),
        }

        if ltv > max_ltv:
            return RuleEvalResult(
                rule_id=self.rule_id,
                rule_name="Loan-to-Value Maximum Bound",
                passed=False,
                reason_id=self.reason_id,
                details={**details, "violation": "ltv_above_threshold"},
                eval_duration_ms=int((time.perf_counter() - start) * 1000),
            )

        return RuleEvalResult(
            rule_id=self.rule_id,
            rule_name="Loan-to-Value Maximum Bound",
            passed=True,
            details=details,
            eval_duration_ms=int((time.perf_counter() - start) * 1000),
        )
