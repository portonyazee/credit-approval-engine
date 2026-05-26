"""Audit event schemas (Pydantic discriminated unions).

Spec reference: tech-spec.md section 4.2 (Audit Trail).

Each ``audit_events.event_type`` has a dedicated Pydantic model with a
``Literal`` discriminator on the ``event_type`` field. The :data:`AuditEventData`
union is used at the repository boundary to validate the JSONB payload
before insert; mismatches trigger a Pydantic ``ValidationError`` and the
write is rejected (fails closed, per spec 1.5 audit must never silently
drop).
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Per-event-type payloads
# ---------------------------------------------------------------------------


class _AuditEventBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RequestReceivedData(_AuditEventBase):
    event_type: Literal["request_received"]
    payload_size_bytes: int = Field(..., ge=0)
    client_id: str
    request_id: str
    payload_hash: str = Field(..., description="SHA-256 of the raw request body.")


class ValidationPassedData(_AuditEventBase):
    event_type: Literal["validation_passed"]
    schema_version: str | None = None


class RuleEvaluatedData(_AuditEventBase):
    event_type: Literal["rule_evaluated"]
    config_version: str
    outcome: Literal["passed", "hard_reject"]
    results: list[dict[str, Any]]


class FeatureBuiltData(_AuditEventBase):
    event_type: Literal["feature_built"]
    completeness_pct: float = Field(..., ge=0.0, le=1.0)
    is_thinfile: bool


class ModelScoredData(_AuditEventBase):
    event_type: Literal["model_scored"]
    model_version: str
    pd_score: float = Field(..., ge=0.0, le=1.0)
    credit_score: int = Field(..., ge=300, le=850)
    is_thinfile: bool
    shap_top_positive: list[str] = Field(default_factory=list)
    shap_top_negative: list[str] = Field(default_factory=list)
    inference_duration_ms: int = Field(..., ge=0)


class DecisionMadeData(_AuditEventBase):
    event_type: Literal["decision_made"]
    outcome: Literal[
        "auto_approve",
        "auto_approve_conditional",
        "refer_review",
        "auto_reject_rule",
        "auto_reject_score",
    ]
    band: Literal["A", "B", "C", "D"] | None = None
    pd_score: float | None = Field(default=None, ge=0.0, le=1.0)
    credit_score: int | None = Field(default=None, ge=300, le=850)
    model_version: str | None = None
    threshold_version: str | None = None
    conditions: dict[str, Any] = Field(default_factory=dict)
    is_thinfile: bool = False


class ErrorEventData(_AuditEventBase):
    event_type: Literal["error"]
    component: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ReviewClaimedData(_AuditEventBase):
    event_type: Literal["review_claimed"]
    analyst_id: str


class ReviewDecidedData(_AuditEventBase):
    event_type: Literal["review_decided"]
    analyst_id: str
    action: Literal["approved", "rejected"]
    notes_length: int = Field(..., ge=50)


# Union with Pydantic-style discriminator on ``event_type``.
AuditEventData = Annotated[
    RequestReceivedData
    | ValidationPassedData
    | RuleEvaluatedData
    | FeatureBuiltData
    | ModelScoredData
    | DecisionMadeData
    | ErrorEventData
    | ReviewClaimedData
    | ReviewDecidedData,
    Field(discriminator="event_type"),
]


# Public list of accepted event types (must stay in sync with the SQL
# CHECK constraint on ``audit_events.event_type``).
AUDIT_EVENT_TYPES: tuple[str, ...] = (
    "request_received",
    "validation_passed",
    "rule_evaluated",
    "feature_built",
    "model_scored",
    "decision_made",
    "error",
    "review_claimed",
    "review_decided",
)


__all__ = [
    "AUDIT_EVENT_TYPES",
    "AuditEventData",
    "DecisionMadeData",
    "ErrorEventData",
    "FeatureBuiltData",
    "ModelScoredData",
    "RequestReceivedData",
    "ReviewClaimedData",
    "ReviewDecidedData",
    "RuleEvaluatedData",
    "ValidationPassedData",
]
