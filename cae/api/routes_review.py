"""Review queue endpoints (analyst dashboard backend).

Spec reference: tech-spec.md section 3.2.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from cae.api.deps import AuthenticatedClient, require_scope
from cae.api.schemas import (
    ReviewDecisionRequest,
    ReviewDecisionResponse,
    ReviewQueueItem,
    ReviewQueueResponse,
)
from cae.audit.logger import AuditLogger
from cae.persistence.db import get_app_session
from cae.persistence.models import (
    AnalystDecision,
    Application,
    Decision as DecisionORM,
    ReviewQueue,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# GET /api/v1/review/queue
# ---------------------------------------------------------------------------


@router.get(
    "/review/queue",
    response_model=ReviewQueueResponse,
    summary="List items waiting for analyst review",
)
async def list_review_queue(
    status: Annotated[str | None, Query(pattern="^(unassigned|claimed|resolved)$")] = None,
    assigned_to: str | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    session: AsyncSession = Depends(get_app_session),
    client: AuthenticatedClient = Depends(require_scope("review:queue")),
) -> ReviewQueueResponse:
    base = (
        select(
            ReviewQueue,
            Application.reference_id,
            DecisionORM.pd_score,
            DecisionORM.credit_score,
            DecisionORM.band,
        )
        .join(Application, Application.id == ReviewQueue.application_id)
        .outerjoin(
            DecisionORM, DecisionORM.application_id == ReviewQueue.application_id
        )
    )

    if status is not None:
        base = base.where(ReviewQueue.status == status)
    if assigned_to is not None:
        base = base.where(ReviewQueue.assigned_to == assigned_to)

    # Count first (cheap with same filters).
    count_stmt = select(func.count()).select_from(base.subquery())
    total = (await session.execute(count_stmt)).scalar_one()

    rows = (
        await session.execute(
            base.order_by(
                ReviewQueue.priority_score.desc(),
                ReviewQueue.sla_deadline.asc(),
            )
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).all()

    items = [
        ReviewQueueItem(
            application_id=str(rq.application_id),
            reference_id=ref_id,
            status=rq.status,
            priority_score=float(rq.priority_score),
            assigned_to=rq.assigned_to,
            claimed_at=rq.claimed_at,
            sla_deadline=rq.sla_deadline,
            pd_score=float(pd) if pd is not None else None,
            credit_score=cs,
            band=band,
        )
        for rq, ref_id, pd, cs, band in rows
    ]

    return ReviewQueueResponse(
        items=items, total=total, page=page, page_size=page_size
    )


# ---------------------------------------------------------------------------
# POST /api/v1/review/{application_id}/claim
# ---------------------------------------------------------------------------


@router.post(
    "/review/{application_id}/claim",
    response_model=ReviewQueueItem,
    summary="Claim a review item for the calling analyst",
)
async def claim_review(
    application_id: UUID,
    session: AsyncSession = Depends(get_app_session),
    client: AuthenticatedClient = Depends(require_scope("review:queue")),
) -> ReviewQueueItem:
    if client.jwt_subject is None:
        raise HTTPException(
            status_code=403,
            detail="JWT subject required to claim a review item",
        )
    analyst_id = client.jwt_subject

    async with session.begin():
        try:
            row = (
                await session.execute(
                    select(ReviewQueue)
                    .where(
                        ReviewQueue.application_id == application_id,
                        ReviewQueue.status == "unassigned",
                    )
                    .with_for_update(nowait=True)
                )
            ).scalar_one_or_none()
        except OperationalError as exc:
            raise HTTPException(
                status_code=409,
                detail="Review item already being processed",
            ) from exc

        if row is None:
            raise HTTPException(status_code=404, detail="Review item not found or already claimed")

        await session.execute(
            update(ReviewQueue)
            .where(ReviewQueue.application_id == application_id)
            .values(
                status="claimed",
                assigned_to=analyst_id,
                claimed_at=datetime.now(tz=timezone.utc),
            )
        )

        await AuditLogger.from_session(session).review_claimed(
            app_id=application_id, analyst_id=analyst_id
        )

    refreshed = (
        await session.execute(
            select(
                ReviewQueue,
                Application.reference_id,
                DecisionORM.pd_score,
                DecisionORM.credit_score,
                DecisionORM.band,
            )
            .join(Application, Application.id == ReviewQueue.application_id)
            .outerjoin(
                DecisionORM, DecisionORM.application_id == ReviewQueue.application_id
            )
            .where(ReviewQueue.application_id == application_id)
        )
    ).first()
    if refreshed is None:
        raise HTTPException(status_code=404, detail="Review item disappeared")
    rq, ref_id, pd, cs, band = refreshed
    return ReviewQueueItem(
        application_id=str(rq.application_id),
        reference_id=ref_id,
        status=rq.status,
        priority_score=float(rq.priority_score),
        assigned_to=rq.assigned_to,
        claimed_at=rq.claimed_at,
        sla_deadline=rq.sla_deadline,
        pd_score=float(pd) if pd is not None else None,
        credit_score=cs,
        band=band,
    )


# ---------------------------------------------------------------------------
# POST /api/v1/review/{application_id}/decide
# ---------------------------------------------------------------------------


@router.post(
    "/review/{application_id}/decide",
    response_model=ReviewDecisionResponse,
    summary="Submit the analyst's manual decision",
)
async def decide_review(
    application_id: UUID,
    payload: ReviewDecisionRequest,
    session: AsyncSession = Depends(get_app_session),
    client: AuthenticatedClient = Depends(require_scope("review:decide")),
) -> ReviewDecisionResponse:
    if client.jwt_subject is None:
        raise HTTPException(
            status_code=403,
            detail="JWT subject required to decide a review item",
        )
    analyst_id = client.jwt_subject

    async with session.begin():
        rq = (
            await session.execute(
                select(ReviewQueue).where(ReviewQueue.application_id == application_id)
            )
        ).scalar_one_or_none()
        if rq is None:
            raise HTTPException(status_code=404, detail="Review item not found")
        if rq.status != "claimed" or rq.assigned_to != analyst_id:
            raise HTTPException(
                status_code=409,
                detail="Review item must be claimed by the calling analyst before deciding",
            )

        session.add(
            AnalystDecision(
                application_id=application_id,
                analyst_id=analyst_id,
                action=payload.action,
                notes=payload.notes,
            )
        )

        await session.execute(
            update(ReviewQueue)
            .where(ReviewQueue.application_id == application_id)
            .values(status="resolved")
        )

        await AuditLogger.from_session(session).review_decided(
            app_id=application_id,
            analyst_id=analyst_id,
            action=payload.action,
            notes_length=len(payload.notes),
        )

    return ReviewDecisionResponse(
        application_id=str(application_id),
        action=payload.action,
        analyst_id=analyst_id,
        decided_at=datetime.now(tz=timezone.utc),
    )


__all__ = ["router"]
