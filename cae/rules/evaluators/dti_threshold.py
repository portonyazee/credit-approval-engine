"""R04 - Debt-to-Income Threshold Limit.

Spec section 3.4 (R04):
* Minimum monthly income (IDR).
* Maximum DTI ratio = (cicilan eksisting + estimasi cicilan baru) / pendapatan total.

Estimasi cicilan baru menggunakan amortisasi flat sederhana (pokok / tenor)
karena bunga belum ditentukan saat pre-screen. Margin keamanan diambil dengan
faktor 1.4 untuk merepresentasikan bunga rata-rata efektif industri.
"""
from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

from cae.rules.contracts import RuleContext, RuleEvalResult
from cae.schemas.credit import CreditApplyRequest

# Pre-screen multiplier converting flat principal/tenor into a payment estimate
# that loosely tracks an effective rate ~12-18% APR. Tunable via params.
_DEFAULT_INSTALLMENT_MULTIPLIER = Decimal("1.4")


class DtiThresholdEvaluator:
    rule_id = "R04"
    reason_id = "DTI_TOO_HIGH"

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult:
        start = time.perf_counter()
        min_income = Decimal(str(params.get("min_monthly_income_idr", 3_000_000)))
        max_dti = Decimal(str(params.get("max_dti_ratio", 0.60)))
        multiplier = Decimal(
            str(params.get("installment_multiplier", _DEFAULT_INSTALLMENT_MULTIPLIER))
        )

        income = request.total_income
        if income < min_income:
            return _fail(
                self.rule_id,
                self.reason_id,
                {
                    "violation": "income_below_minimum",
                    "income_total": str(income),
                    "min_income": str(min_income),
                },
                start,
            )

        principal = request.loan_principal
        tenor = request.kredit.tenor_bulan
        if tenor <= 0:
            return _fail(
                self.rule_id,
                self.reason_id,
                {"violation": "invalid_tenor", "tenor_bulan": tenor},
                start,
            )

        # Estimasi cicilan baru per bulan.
        new_installment = (principal / Decimal(tenor)) * multiplier

        existing_obligations = request.finansial.cicilan_lain_bulanan
        total_obligations = existing_obligations + new_installment
        dti = (total_obligations / income).quantize(Decimal("0.0001"))

        details: dict[str, Any] = {
            "income_total": str(income),
            "existing_obligations": str(existing_obligations),
            "new_installment_estimate": str(new_installment.quantize(Decimal("0.01"))),
            "dti_ratio": str(dti),
            "max_dti_ratio": str(max_dti),
            "installment_multiplier": str(multiplier),
        }

        if dti > max_dti:
            return _fail(
                self.rule_id,
                self.reason_id,
                {**details, "violation": "dti_above_threshold"},
                start,
            )

        return RuleEvalResult(
            rule_id=self.rule_id,
            rule_name="Debt-to-Income Threshold Limit",
            passed=True,
            details=details,
            eval_duration_ms=int((time.perf_counter() - start) * 1000),
        )


def _fail(rule_id: str, reason_id: str, details: dict[str, Any], start: float) -> RuleEvalResult:
    return RuleEvalResult(
        rule_id=rule_id,
        rule_name="Debt-to-Income Threshold Limit",
        passed=False,
        reason_id=reason_id,
        details=details,
        eval_duration_ms=int((time.perf_counter() - start) * 1000),
    )
