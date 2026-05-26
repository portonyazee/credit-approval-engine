"""GET /api/v1/audit/{reference_id} - audit-trail retrieval.

Spec reference: tech-spec.md section 3.2.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cae.api.deps import AuthenticatedClient, require_scope
from cae.api.schemas import (
    AuditEventResponse,
    AuditTrailResponse,
)
from cae.persistence.db import get_app_session
from cae.persistence.models import (
    Application,
    AuditEvent,
    Decision as DecisionORM,
)

router = APIRouter()


@router.get(
    "/audit/{reference_id}",
    response_model=AuditTrailResponse,
    summary="Return the full audit trail for an application",
)
async def get_audit_trail(
    reference_id: str,
    session: AsyncSession = Depends(get_app_session),
    client: AuthenticatedClient = Depends(require_scope("audit:read")),
) -> AuditTrailResponse:
    application = (
        await session.execute(
            select(Application).where(Application.reference_id == reference_id)
        )
    ).scalar_one_or_none()

    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")

    decision = (
        await session.execute(
            select(DecisionORM).where(DecisionORM.application_id == application.id)
        )
    ).scalar_one_or_none()

    events = (
        await session.execute(
            select(AuditEvent)
            .where(AuditEvent.application_id == application.id)
            .order_by(AuditEvent.id.asc())
        )
    ).scalars().all()

    return AuditTrailResponse(
        application_id=str(application.id),
        reference_id=application.reference_id,
        submitted_at=application.submitted_at,
        status=application.status,
        decision=_decision_to_dict(decision) if decision is not None else None,
        events=[
            AuditEventResponse(
                id=e.id,
                event_type=e.event_type,
                event_data=e.event_data,
                actor=e.actor,
                created_at=e.created_at,
            )
            for e in events
        ],
    )


def _decision_to_dict(decision: DecisionORM) -> dict:
    return {
        "outcome": decision.outcome,
        "band": decision.band,
        "pd_score": float(decision.pd_score) if decision.pd_score is not None else None,
        "credit_score": decision.credit_score,
        "model_version": decision.model_version,
        "conditions": decision.conditions or {},
        "decided_at": decision.decided_at.isoformat() if decision.decided_at else None,
        "decision_reason": decision.decision_reason or {},
        "processing_time_ms": decision.processing_time_ms,
    }


__all__ = ["router"]
