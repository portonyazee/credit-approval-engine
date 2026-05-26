"""R02 - Duplicate Application Filter.

Spec section 3.4 (R02). Two-tier check:
1. Hot Redis lookup: ``dedup:{nik_hash}`` (TTL = 30 days, spec 2.4).
2. PostgreSQL fallback over ``applications`` table within the lookback
   window. On hit we re-prime Redis so subsequent calls short-circuit.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from cae.persistence.models import Application
from cae.rules.contracts import RuleContext, RuleEvalResult
from cae.schemas.credit import CreditApplyRequest


class DuplicateApplicationEvaluator:
    rule_id = "R02"
    reason_id = "DUPLICATE_APPLICATION"

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult:
        start = time.perf_counter()
        lookback_days: int = int(params.get("lookback_days", 30))
        redis_key = f"dedup:{ctx.nik_hash}"

        # 1. Redis hot path
        cached = await ctx.redis.get(redis_key)
        if cached is not None:
            value = cached.decode("utf-8") if isinstance(cached, bytes) else str(cached)
            # Don't flag as duplicate if the cached value is the current
            # application's own id (replay safety for retries).
            if ctx.application_id and value == ctx.application_id:
                duration_ms = int((time.perf_counter() - start) * 1000)
                return RuleEvalResult(
                    rule_id=self.rule_id,
                    rule_name="Duplicate Application Filter",
                    passed=True,
                    details={"source": "redis_cache_self_match"},
                    eval_duration_ms=duration_ms,
                )

            duration_ms = int((time.perf_counter() - start) * 1000)
            return RuleEvalResult(
                rule_id=self.rule_id,
                rule_name="Duplicate Application Filter",
                passed=False,
                reason_id=self.reason_id,
                details={
                    "source": "redis_cache",
                    "original_application_id": value,
                    "lookback_days": lookback_days,
                },
                eval_duration_ms=duration_ms,
            )

        # 2. Postgres fallback
        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=lookback_days)
        result = await ctx.db.execute(
            select(Application.id)
            .where(
                Application.nik_hash == ctx.nik_hash,
                Application.submitted_at > cutoff,
                Application.status != "error",
            )
            .limit(1)
        )
        row = result.first()
        if row is not None and (
            ctx.application_id is None or str(row.id) != ctx.application_id
        ):
            await ctx.redis.set(redis_key, str(row.id), ex=lookback_days * 86400)
            duration_ms = int((time.perf_counter() - start) * 1000)
            return RuleEvalResult(
                rule_id=self.rule_id,
                rule_name="Duplicate Application Filter",
                passed=False,
                reason_id=self.reason_id,
                details={
                    "source": "postgres_db",
                    "original_application_id": str(row.id),
                    "lookback_days": lookback_days,
                },
                eval_duration_ms=duration_ms,
            )

        duration_ms = int((time.perf_counter() - start) * 1000)
        return RuleEvalResult(
            rule_id=self.rule_id,
            rule_name="Duplicate Application Filter",
            passed=True,
            eval_duration_ms=duration_ms,
        )
