"""Credit apply endpoint.

Spec reference: tech-spec.md section 3.1 (POST /api/v1/credit/apply).
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request

from cae.api.deps import (
    RequestContext,
    get_idempotency_record,
    get_request_context,
    store_idempotency_response,
)
from cae.api.schemas import (
    CreditApplyResponse,
    DecisionExplanationResponse,
    DecisionFactor,
    DecisionPayload,
)
from cae.audit.logger import AuditLogger
from cae.core.exceptions import DuplicateApplicationException
from cae.core.security import hash_nik, nik_last4
from cae.features.store import FeatureStore
from cae.persistence.db import (
    app_session_factory,
    features_session_factory,
)
from cae.pipeline.context import (
    PipelineContext,
    compute_payload_hash,
    serialise_payload,
)
from cae.pipeline.decision_pipeline import (
    PipelineResult,
    run_decision_pipeline,
)
from cae.schemas.credit import CreditApplyRequest

router = APIRouter()


# ---------------------------------------------------------------------------
# POST /api/v1/credit/apply
# ---------------------------------------------------------------------------


@router.post(
    "/credit/apply",
    response_model=CreditApplyResponse,
    summary="Submit a credit application for evaluation",
)
async def apply_credit(
    request: Request,
    payload: CreditApplyRequest,
    rctx: RequestContext = Depends(get_request_context),
    cached: dict | None = Depends(get_idempotency_record),
) -> CreditApplyResponse:
    """Run the decision pipeline and return the engine's verdict."""
    payload_bytes = serialise_payload(payload.model_dump(mode="json"))
    payload_hash = compute_payload_hash(payload_bytes)

    # Idempotency replay handling (spec 3.1).
    if cached is not None:
        if cached.get("payload_hash") != payload_hash:
            raise DuplicateApplicationException(
                "X-Request-ID reused with a different payload",
                details={"reason": "payload_hash_mismatch"},
            )
        return CreditApplyResponse.model_validate(cached["response"])

    # Build per-request session, audit logger, and feature store.
    app_session = app_session_factory()()
    features_session = features_session_factory()()
    try:
        nik = payload.applicant.nik
        ctx = PipelineContext(
            request_id=rctx.request_id,
            client_id=rctx.client.client_id,
            nik_hash=hash_nik(nik),
            nik_last4=nik_last4(nik),
            payload_hash=payload_hash,
            payload_size_bytes=len(payload_bytes),
            db_session=app_session,
            audit=AuditLogger.from_session(app_session),
            rule_engine=request.app.state.rule_engine,
            feature_store=FeatureStore(features_session, request.app.state.redis),
            slik_client=request.app.state.slik_client,
            predictor=request.app.state.predictor,
            thinfile_predictor=request.app.state.thinfile_predictor,
            policy=request.app.state.decision_policy,
            redis=request.app.state.redis,
        )

        result = await run_decision_pipeline(payload, ctx)
        response = _build_response(result)

        await store_idempotency_response(
            request,
            request_id=rctx.request_id,
            api_key_id=rctx.client.api_key_id,
            payload_hash=payload_hash,
            response_dict=response.model_dump(mode="json"),
        )
        return response
    finally:
        await features_session.close()
        await app_session.close()


# ---------------------------------------------------------------------------
# Response shaping
# ---------------------------------------------------------------------------


def _build_response(result: PipelineResult) -> CreditApplyResponse:
    decision = result.decision
    explanation = DecisionExplanationResponse(
        positive_factors=[
            DecisionFactor(
                feature=f["feature"],
                framework=f.get("framework", "unknown"),
                impact=f.get("impact", "LOW"),
                description=f.get("description", ""),
            )
            for f in decision.decision_reason.positive_factors
        ],
        negative_factors=[
            DecisionFactor(
                feature=f["feature"],
                framework=f.get("framework", "unknown"),
                impact=f.get("impact", "LOW"),
                description=f.get("description", ""),
            )
            for f in decision.decision_reason.negative_factors
        ],
        rejected_by_rule=decision.decision_reason.rejected_by_rule,
        rule_name=decision.decision_reason.rule_name,
        reason_id=decision.decision_reason.reason_id,
        reason_id_human=decision.decision_reason.reason_id_human,
        framework=decision.decision_reason.framework,
    )

    payload = DecisionPayload(
        outcome=decision.outcome,
        band=decision.band,
        pd_score=decision.pd_score,
        credit_score=decision.credit_score,
        model_version=decision.model_version,
        conditions=decision.conditions,
        explanation=explanation,
        review_sla_deadline=result.review_sla_deadline,
    )

    status = "pending_review" if decision.outcome == "refer_review" else "decided"
    return CreditApplyResponse(
        application_id=str(result.application_id),
        reference_id=result.reference_id,
        status=status,
        decision=payload,
        processing_time_ms=result.processing_time_ms,
        decided_at=decision.decided_at or datetime.now(tz=timezone.utc),
    )


__all__ = ["router"]
