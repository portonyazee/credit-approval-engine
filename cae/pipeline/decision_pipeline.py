"""Decision pipeline orchestrator.

Spec reference: tech-spec.md section 3.3 (Pipeline Orchestration).

Stage layout (mirrors the spec pseudocode):

1. **Persist application** + emit ``request_received`` audit event.
2. **Rule engine**: hard-reject short-circuit returns ``auto_reject_rule``
   without invoking the model.
3. **SLIK fetch + feature build**: SLIK failures degrade to thin-file. The
   feature builder runs in parallel (asyncio.gather) inside the builder.
4. **Scoring**: LightGBM for full-file, ThinFilePredictor for thin-file
   payloads. Audit captures pd_score, credit_score, top SHAP factors.
5. **Decision policy**: maps PD -> band -> outcome. ``refer_review``
   enqueues a row in ``review_queue`` for the cae-review-ui.

Transactional rules (spec 3.3):
* Audit emits MUST happen inside the same transaction as the business
  write that triggered them.
* Errors propagate. The orchestrator does not silently swallow
  exceptions; the API layer maps them to HTTP responses.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID

from uuid_extensions import uuid7

from cae.audit.logger import AuditLogger
from cae.core.exceptions import (
    CAEException,
    CircuitBreakerOpenException,
    ServiceDegradedException,
    UpstreamSlikUnavailableException,
)
from cae.core.logging import get_logger
from cae.decision.policy import (
    DecisionPolicy,
    apply_decision_policy,
    build_hard_reject_decision,
)
from cae.decision.schemas import DecisionRecord
from cae.features.builders import build_feature_vector
from cae.features.schema import FeatureVector
from cae.persistence.models import (
    Application,
    Decision as DecisionORM,
    ReviewQueue,
)
from cae.pipeline.context import PipelineContext, utc_now
from cae.rules.contracts import RuleContext, RuleExecutionReport
from cae.scoring.schemas import ScoreResult
from cae.schemas.credit import CreditApplyRequest

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public DTO
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PipelineResult:
    """Aggregated output handed back to the API layer."""

    application_id: UUID
    reference_id: str
    decision: DecisionRecord
    processing_time_ms: int
    review_sla_deadline: datetime | None = None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


async def run_decision_pipeline(
    request: CreditApplyRequest,
    ctx: PipelineContext,
) -> PipelineResult:
    """Execute the 5-stage decision pipeline. See module docstring."""
    start_at = utc_now()

    application_id = uuid7()
    reference_id = _build_reference_id(application_id, start_at)
    ctx.application_id = application_id
    ctx.reference_id = reference_id

    # ---- Stage 1: persist application + audit request_received -------
    payload_dict = request.model_dump(mode="json", exclude={"applicant"}) | {
        "applicant": _redacted_applicant(request),
    }
    async with ctx.db_session.begin():
        ctx.db_session.add(
            Application(
                id=application_id,
                reference_id=reference_id,
                nik_hash=ctx.nik_hash,
                nik_last4=ctx.nik_last4,
                payload=payload_dict,
                client_id=ctx.client_id,
                submitted_at=start_at,
                status="processing",
            )
        )
        await ctx.audit.request_received(
            app_id=application_id,
            client_id=ctx.client_id,
            request_id=ctx.request_id,
            payload_size_bytes=ctx.payload_size_bytes,
            payload_hash=ctx.payload_hash,
        )

    # ---- Stage 2: rule engine ----------------------------------------
    rule_ctx = RuleContext(
        nik_hash=ctx.nik_hash,
        nik_last4=ctx.nik_last4,
        db=ctx.db_session,
        redis=ctx.redis,
        application_id=str(application_id),
    )

    realtime_slik: dict[str, Any] | None = None  # populated later when fetched

    # Run the rule engine inside the same transaction as the audit emit so
    # the implicit autobegin triggered by rule SELECTs is committed by the
    # outer ``async with`` block.
    async with ctx.db_session.begin():
        rule_report = await ctx.rule_engine.execute(request, rule_ctx)
        audit_outcome = "hard_reject" if rule_report.hard_rejected else "passed"
        await ctx.audit.rule_evaluated(
            app_id=application_id,
            config_version=rule_report.config_version,
            outcome=audit_outcome,
            results=[r.to_audit_dict() for r in rule_report.results],
        )

    if rule_report.hard_rejected:
        return await _finish_with_hard_reject(
            ctx, application_id, reference_id, rule_report, start_at
        )

    # ---- Stage 3: SLIK fetch + feature build -------------------------
    realtime_slik = await _fetch_slik_safely(request, ctx, application_id)

    async with ctx.db_session.begin():
        feature_vector = await build_feature_vector(
            request, realtime_slik, ctx.builder_context()
        )
        await ctx.audit.feature_built(
            app_id=application_id,
            completeness_pct=feature_vector.feature_completeness_pct,
            is_thinfile=feature_vector.is_thinfile,
        )

    # ---- Stage 4: scoring --------------------------------------------
    score = await _score_with_fallback(feature_vector, ctx, application_id)

    async with ctx.db_session.begin():
        await ctx.audit.model_scored(
            app_id=application_id,
            model_version=score.model_version,
            pd_score=score.pd_score,
            credit_score=score.credit_score,
            is_thinfile=score.is_thinfile,
            shap_top_positive=[f.feature for f in score.shap_top_positive],
            shap_top_negative=[f.feature for f in score.shap_top_negative],
            inference_duration_ms=score.inference_duration_ms,
        )

    # ---- Stage 5: decision policy ------------------------------------
    decision = apply_decision_policy(score, feature_vector, request, ctx.policy.config)

    review_deadline: datetime | None = None
    async with ctx.db_session.begin():
        await _persist_decision(
            ctx,
            application_id,
            decision,
            processing_start=start_at,
        )
        if decision.outcome == "refer_review":
            review_deadline = await _enqueue_review(ctx, application_id, score)
        await ctx.audit.decision_made(
            app_id=application_id,
            outcome=decision.outcome,
            band=decision.band,
            pd_score=decision.pd_score,
            credit_score=decision.credit_score,
            model_version=decision.model_version,
            threshold_version=decision.threshold_version,
            conditions=decision.conditions,
            is_thinfile=decision.is_thinfile,
        )
        await _mark_application_status(ctx, application_id, "decided")

    elapsed_ms = int((utc_now() - start_at).total_seconds() * 1000)
    return PipelineResult(
        application_id=application_id,
        reference_id=reference_id,
        decision=decision,
        processing_time_ms=elapsed_ms,
        review_sla_deadline=review_deadline,
    )


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------


async def _fetch_slik_safely(
    request: CreditApplyRequest,
    ctx: PipelineContext,
    application_id: UUID,
) -> dict[str, Any] | None:
    """Best-effort SLIK fetch. SLIK outages degrade to thin-file (spec 1.5)."""
    try:
        return await ctx.slik_client.fetch_realtime_with_cache(
            nik=request.applicant.nik,
            nik_hash=ctx.nik_hash,
        )
    except (CircuitBreakerOpenException, UpstreamSlikUnavailableException) as exc:
        logger.warning(
            "slik_fetch_failed_degrading_to_thinfile",
            application_id=str(application_id),
            reason=exc.code,
        )
        async with ctx.db_session.begin():
            await ctx.audit.error(
                app_id=application_id,
                component="slik",
                message=exc.message,
                details={
                    "reason": exc.details.get("reason") or exc.code,
                    "code": exc.code,
                },
            )
        return None


async def _score_with_fallback(
    feature_vector: FeatureVector,
    ctx: PipelineContext,
    application_id: UUID,
) -> ScoreResult:
    """Pick predictor based on thin-file flag, fall back if model load fails."""
    use_thin = feature_vector.is_thinfile
    if not use_thin:
        try:
            return await ctx.predictor.predict(feature_vector)
        except ServiceDegradedException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "lightgbm_predict_failed_using_thinfile",
                application_id=str(application_id),
            )
            async with ctx.db_session.begin():
                await ctx.audit.error(
                    app_id=application_id,
                    component="lightgbm",
                    message=str(exc),
                    details={"fallback": "thinfile"},
                )
            use_thin = True

    return await ctx.thinfile_predictor.predict(feature_vector)


async def _finish_with_hard_reject(
    ctx: PipelineContext,
    application_id: UUID,
    reference_id: str,
    rule_report: RuleExecutionReport,
    start_at: datetime,
) -> PipelineResult:
    rule_result = rule_report.first_hard_reject()
    assert rule_result is not None  # guaranteed by hard_rejected check

    decision = build_hard_reject_decision(
        rule_result, threshold_version=ctx.policy.version
    )

    async with ctx.db_session.begin():
        await _persist_decision(
            ctx,
            application_id,
            decision,
            processing_start=start_at,
        )
        await ctx.audit.decision_made(
            app_id=application_id,
            outcome=decision.outcome,
            band=decision.band,
            pd_score=decision.pd_score,
            credit_score=decision.credit_score,
            model_version=decision.model_version,
            threshold_version=decision.threshold_version,
            conditions=decision.conditions,
            is_thinfile=decision.is_thinfile,
        )
        await _mark_application_status(ctx, application_id, "decided")

    elapsed_ms = int((utc_now() - start_at).total_seconds() * 1000)
    return PipelineResult(
        application_id=application_id,
        reference_id=reference_id,
        decision=decision,
        processing_time_ms=elapsed_ms,
    )


async def _persist_decision(
    ctx: PipelineContext,
    application_id: UUID,
    decision: DecisionRecord,
    processing_start: datetime,
) -> None:
    elapsed_ms = int((utc_now() - processing_start).total_seconds() * 1000)
    pd_value = (
        Decimal(str(decision.pd_score)).quantize(Decimal("0.0001"))
        if decision.pd_score is not None
        else None
    )
    ctx.db_session.add(
        DecisionORM(
            application_id=application_id,
            outcome=decision.outcome,
            band=decision.band,
            pd_score=pd_value,
            credit_score=decision.credit_score,
            model_version=decision.model_version,
            decision_reason=decision.decision_reason.model_dump(mode="json"),
            conditions=decision.conditions or {},
            processing_time_ms=elapsed_ms,
            decided_at=decision.decided_at,
        )
    )


async def _enqueue_review(
    ctx: PipelineContext,
    application_id: UUID,
    score: ScoreResult,
) -> datetime:
    """Push a row onto the analyst review queue. Returns SLA deadline."""
    deadline = utc_now() + timedelta(hours=24)
    priority = Decimal(str(round(score.priority_score, 2))).quantize(Decimal("0.01"))
    ctx.db_session.add(
        ReviewQueue(
            application_id=application_id,
            status="unassigned",
            priority_score=priority,
            sla_deadline=deadline,
        )
    )
    return deadline


async def _mark_application_status(
    ctx: PipelineContext, application_id: UUID, status: str
) -> None:
    from sqlalchemy import update

    await ctx.db_session.execute(
        update(Application).where(Application.id == application_id).values(status=status)
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_reference_id(application_id: UUID, when: datetime) -> str:
    """Format ``CAE-YYYYMMDD-<base32-of-uuid>`` (spec 2.2 reference_id)."""
    import base64

    date_part = when.strftime("%Y%m%d")
    raw = application_id.bytes
    b32 = base64.b32encode(raw).rstrip(b"=").decode("ascii")[:8].upper()
    return f"CAE-{date_part}-{b32}"


def _redacted_applicant(request: CreditApplyRequest) -> dict[str, Any]:
    """Strip plaintext NIK/phone/email from the persisted payload (spec 4.4)."""
    raw = request.applicant.model_dump(mode="json")
    raw.pop("nik", None)
    raw["nik_last4"] = request.applicant.nik[-4:]
    raw.pop("no_telepon", None)
    raw.pop("email", None)
    if isinstance(raw.get("alamat"), dict):
        raw["alamat"].pop("jalan", None)
    return raw


__all__ = ["PipelineResult", "run_decision_pipeline"]
