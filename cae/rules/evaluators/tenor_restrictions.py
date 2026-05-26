"""R07 - Maximum Tenure Restrictions.

Spec section 3.4 (R07):
* BARU vehicle: tenor maksimal 72 bulan.
* BEKAS vehicle: tenor maksimal 60 bulan.
"""
from __future__ import annotations

import time
from typing import Any

from cae.rules.contracts import RuleContext, RuleEvalResult
from cae.schemas.credit import CreditApplyRequest


class TenorRestrictionsEvaluator:
    rule_id = "R07"
    reason_id = "TENOR_EXCEEDED"

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult:
        start = time.perf_counter()
        max_baru = int(params.get("max_tenor_baru_months", 72))
        max_bekas = int(params.get("max_tenor_bekas_months", 60))

        kondisi = request.kendaraan.kondisi
        limit = max_baru if kondisi == "BARU" else max_bekas
        tenor = request.kredit.tenor_bulan

        details: dict[str, Any] = {
            "kondisi": kondisi,
            "tenor_bulan": tenor,
            "max_tenor_allowed": limit,
        }

        if tenor > limit:
            return RuleEvalResult(
                rule_id=self.rule_id,
                rule_name="Maximum Tenure Restrictions",
                passed=False,
                reason_id=self.reason_id,
                details={**details, "violation": "tenor_above_limit"},
                eval_duration_ms=int((time.perf_counter() - start) * 1000),
            )

        return RuleEvalResult(
            rule_id=self.rule_id,
            rule_name="Maximum Tenure Restrictions",
            passed=True,
            details=details,
            eval_duration_ms=int((time.perf_counter() - start) * 1000),
        )
