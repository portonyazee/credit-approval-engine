"""API request/response DTOs.

Spec reference: tech-spec.md section 3.1 (POST /api/v1/credit/apply contract).

Kept separate from ``cae.schemas.credit`` because:
* That module is the pure domain DTO shared by pipeline + rule engine.
* This module is the wire contract: response envelope + error shape +
  audit/review payloads. Bumping a field here doesn't necessarily change
  the domain contract.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Decision response (POST /api/v1/credit/apply)
# ---------------------------------------------------------------------------


class DecisionFactor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    framework: str
    impact: Literal["LOW", "MEDIUM", "HIGH"]
    description: str = ""


class DecisionExplanationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    positive_factors: list[DecisionFactor] = Field(default_factory=list)
    negative_factors: list[DecisionFactor] = Field(default_factory=list)
    rejected_by_rule: str | None = None
    rule_name: str | None = None
    reason_id: str | None = None
    reason_id_human: str | None = None
    framework: str | None = None


class DecisionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal[
        "auto_approve",
        "auto_approve_conditional",
        "refer_review",
        "auto_reject_rule",
        "auto_reject_score",
    ]
    band: Literal["A", "B", "C", "D"] | None = None
    pd_score: float | None = None
    credit_score: int | None = None
    model_version: str | None = None
    conditions: dict[str, Any] = Field(default_factory=dict)
    explanation: DecisionExplanationResponse = Field(
        default_factory=DecisionExplanationResponse
    )
    review_sla_deadline: datetime | None = None


class CreditApplyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str
    reference_id: str
    status: Literal["decided", "pending_review"]
    decision: DecisionPayload
    processing_time_ms: int
    decided_at: datetime


# ---------------------------------------------------------------------------
# Error envelope (spec 3.1)
# ---------------------------------------------------------------------------


class ErrorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None
    timestamp: datetime


class ErrorEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: ErrorPayload


# ---------------------------------------------------------------------------
# Audit retrieval (GET /api/v1/audit/{reference_id})
# ---------------------------------------------------------------------------


class AuditEventResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    event_type: str
    event_data: dict[str, Any]
    actor: str
    created_at: datetime


class AuditTrailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str
    reference_id: str
    submitted_at: datetime
    status: str
    decision: dict[str, Any] | None = None
    events: list[AuditEventResponse]


# ---------------------------------------------------------------------------
# Review endpoints
# ---------------------------------------------------------------------------


class ReviewQueueItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str
    reference_id: str
    status: Literal["unassigned", "claimed", "resolved"]
    priority_score: float
    assigned_to: str | None = None
    claimed_at: datetime | None = None
    sla_deadline: datetime
    pd_score: float | None = None
    credit_score: int | None = None
    band: str | None = None


class ReviewQueueResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ReviewQueueItem]
    total: int
    page: int
    page_size: int


class ReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["approved", "rejected"]
    notes: str = Field(..., min_length=50, max_length=2000)


class ReviewDecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str
    action: Literal["approved", "rejected"]
    analyst_id: str
    decided_at: datetime


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded", "down"]
    version: str = "0.1.0"
    components: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "AuditEventResponse",
    "AuditTrailResponse",
    "CreditApplyResponse",
    "DecisionExplanationResponse",
    "DecisionFactor",
    "DecisionPayload",
    "ErrorEnvelope",
    "ErrorPayload",
    "HealthResponse",
    "ReviewDecisionRequest",
    "ReviewDecisionResponse",
    "ReviewQueueItem",
    "ReviewQueueResponse",
]
