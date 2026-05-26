"""Decision-layer DTOs.

Spec reference:
* tech-spec.md section 3.7 (Decision Policy)
* tech-spec.md section 2.2 (decisions table) - shapes here mirror the row
  layout so the audit logger can persist them with minimal mapping.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# Outcome literals match the SQL CHECK constraint on ``decisions.outcome``.
DecisionOutcome = Literal[
    "auto_approve",
    "auto_approve_conditional",
    "refer_review",
    "auto_reject_rule",
    "auto_reject_score",
]
RiskBand = Literal["A", "B", "C", "D"]


class DecisionExplanation(BaseModel):
    """Pretty-printed explanation block consumed by the API response."""

    model_config = ConfigDict(extra="forbid")

    positive_factors: list[dict[str, Any]] = Field(default_factory=list)
    negative_factors: list[dict[str, Any]] = Field(default_factory=list)
    rejected_by_rule: str | None = None
    rule_name: str | None = None
    reason_id: str | None = None
    reason_id_human: str | None = None
    framework: str | None = None


class DecisionRecord(BaseModel):
    """Final engine decision aligned with the ``decisions`` table.

    The ``audit_record`` helper produces a JSON-serialisable dict that the
    audit logger emits as ``event_type=decision_made``.
    """

    model_config = ConfigDict(extra="forbid")

    outcome: DecisionOutcome
    band: RiskBand | None = None
    pd_score: float | None = Field(default=None, ge=0.0, le=1.0)
    credit_score: int | None = Field(default=None, ge=300, le=850)
    model_version: str | None = None
    decision_reason: DecisionExplanation = Field(default_factory=DecisionExplanation)
    conditions: dict[str, Any] = Field(default_factory=dict)
    is_thinfile: bool = False
    threshold_version: str | None = None
    decided_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "band": self.band,
            "pd_score": self.pd_score,
            "credit_score": self.credit_score,
            "model_version": self.model_version,
            "is_thinfile": self.is_thinfile,
            "threshold_version": self.threshold_version,
            "conditions": self.conditions,
        }


__all__ = [
    "DecisionExplanation",
    "DecisionOutcome",
    "DecisionRecord",
    "RiskBand",
]
