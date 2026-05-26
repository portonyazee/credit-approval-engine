"""R01 - NIK Blacklist Check.

Spec section 3.4 (R01) and 2.2 (``blacklist_nik`` table).

Two-source check:
1. Internal denylist ``blacklist_nik`` filtered by active expiry window.
2. SLIK OJK snapshot - any facility with ``kolektibilitas == 5``
   (kredit macet) auto-rejects.
"""
from __future__ import annotations

import time
from typing import Any

from sqlalchemy import select

from cae.persistence.models import BlacklistNIK
from cae.rules.contracts import RuleContext, RuleEvalResult
from cae.schemas.credit import CreditApplyRequest


class NikBlacklistEvaluator:
    rule_id = "R01"
    reason_id = "NIK_BLACKLISTED"

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult:
        start = time.perf_counter()

        # 1. Internal denylist lookup (SHA-256 hash + active expiry).
        result = await ctx.db.execute(
            select(BlacklistNIK.id, BlacklistNIK.reason, BlacklistNIK.expires_at).where(
                BlacklistNIK.nik_hash == ctx.nik_hash
            )
        )
        for row in result.all():
            expires_at = row.expires_at
            if expires_at is None or expires_at > _now_aware():
                duration_ms = int((time.perf_counter() - start) * 1000)
                return RuleEvalResult(
                    rule_id=self.rule_id,
                    rule_name="NIK Blacklist Check",
                    passed=False,
                    reason_id=self.reason_id,
                    details={
                        "source": "internal_db",
                        "blacklist_id": str(row.id),
                        "reason": row.reason,
                    },
                    eval_duration_ms=duration_ms,
                )

        # 2. SLIK kolektibilitas 5 short-circuit.
        snapshot = ctx.slik_snapshot or {}
        for fac in snapshot.get("fasilitas", []) or []:
            if int(fac.get("kolektibilitas", 0)) == 5:
                duration_ms = int((time.perf_counter() - start) * 1000)
                return RuleEvalResult(
                    rule_id=self.rule_id,
                    rule_name="NIK Blacklist Check",
                    passed=False,
                    reason_id=self.reason_id,
                    details={
                        "source": "slik_ojk_kol_5",
                        "bank": fac.get("nama_pelapor"),
                    },
                    eval_duration_ms=duration_ms,
                )

        duration_ms = int((time.perf_counter() - start) * 1000)
        return RuleEvalResult(
            rule_id=self.rule_id,
            rule_name="NIK Blacklist Check",
            passed=True,
            eval_duration_ms=duration_ms,
        )


def _now_aware():
    from datetime import datetime, timezone
    return datetime.now(tz=timezone.utc)
