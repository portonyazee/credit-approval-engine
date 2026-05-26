"""R03 - Applicant Age Range Bounds.

Spec section 3.4 (R03):
* Minimum age at submission: 21 years.
* Maximum age at the end of the financing tenor: 65 years.

Both limits are configurable via params.
"""
from __future__ import annotations

import time
from datetime import date
from typing import Any

from cae.rules.contracts import RuleContext, RuleEvalResult
from cae.schemas.credit import CreditApplyRequest


class AgeBoundsEvaluator:
    rule_id = "R03"
    reason_id = "AGE_OUT_OF_RANGE"

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult:
        start = time.perf_counter()
        min_age: int = int(params.get("min_age", 21))
        max_age_at_end: int = int(params.get("max_age_at_tenor_end", 65))

        today = date.today()
        dob = request.applicant.tanggal_lahir
        age_now = _years_between(dob, today)

        # Approximate "age at end of tenor" by adding tenor months / 12.
        tenor_years = request.kredit.tenor_bulan / 12
        age_at_tenor_end = age_now + tenor_years

        details: dict[str, Any] = {
            "age_now": age_now,
            "age_at_tenor_end": round(age_at_tenor_end, 2),
            "tenor_months": request.kredit.tenor_bulan,
            "min_age": min_age,
            "max_age_at_tenor_end": max_age_at_end,
        }

        if age_now < min_age:
            return RuleEvalResult(
                rule_id=self.rule_id,
                rule_name="Applicant Age Range Bounds",
                passed=False,
                reason_id=self.reason_id,
                details={**details, "violation": "below_min_age"},
                eval_duration_ms=int((time.perf_counter() - start) * 1000),
            )

        if age_at_tenor_end > max_age_at_end:
            return RuleEvalResult(
                rule_id=self.rule_id,
                rule_name="Applicant Age Range Bounds",
                passed=False,
                reason_id=self.reason_id,
                details={**details, "violation": "exceeds_max_age_at_tenor_end"},
                eval_duration_ms=int((time.perf_counter() - start) * 1000),
            )

        return RuleEvalResult(
            rule_id=self.rule_id,
            rule_name="Applicant Age Range Bounds",
            passed=True,
            details=details,
            eval_duration_ms=int((time.perf_counter() - start) * 1000),
        )


def _years_between(start: date, end: date) -> int:
    """Whole years between two dates (calendar-aware)."""
    years = end.year - start.year
    if (end.month, end.day) < (start.month, start.day):
        years -= 1
    return years
