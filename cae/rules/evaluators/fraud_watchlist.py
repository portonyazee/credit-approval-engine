"""R06 - Fraud Risk Watchlist Cross-Check.

Spec section 3.4 (R06) and 2.2 (``fraud_watchlist``).

Any active entry on the internal fraud watchlist (HIGH or CRITICAL) is an
automatic hard reject. The pipeline pre-hashes the applicant NIK so this
evaluator never sees plaintext PII.
"""
from __future__ import annotations

import time
from typing import Any

from sqlalchemy import select

from cae.persistence.models import FraudWatchlist
from cae.rules.contracts import RuleContext, RuleEvalResult
from cae.schemas.credit import CreditApplyRequest


class FraudWatchlistEvaluator:
    rule_id = "R06"
    reason_id = "FRAUD_FLAGGED"

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult:
        start = time.perf_counter()

        result = await ctx.db.execute(
            select(
                FraudWatchlist.id,
                FraudWatchlist.fraud_type,
                FraudWatchlist.risk_level,
                FraudWatchlist.reported_at,
            ).where(FraudWatchlist.nik_hash == ctx.nik_hash)
        )

        rows = result.all()
        if rows:
            # Pick the highest-severity entry for the audit detail.
            severity_order = {"CRITICAL": 0, "HIGH": 1}
            top = sorted(
                rows, key=lambda r: severity_order.get(r.risk_level, 99)
            )[0]
            duration_ms = int((time.perf_counter() - start) * 1000)
            return RuleEvalResult(
                rule_id=self.rule_id,
                rule_name="Fraud Risk Watchlist Cross-Check",
                passed=False,
                reason_id=self.reason_id,
                details={
                    "watchlist_id": str(top.id),
                    "fraud_type": top.fraud_type,
                    "risk_level": top.risk_level,
                    "match_count": len(rows),
                },
                eval_duration_ms=duration_ms,
            )

        return RuleEvalResult(
            rule_id=self.rule_id,
            rule_name="Fraud Risk Watchlist Cross-Check",
            passed=True,
            eval_duration_ms=int((time.perf_counter() - start) * 1000),
        )
