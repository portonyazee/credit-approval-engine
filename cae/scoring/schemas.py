"""Score-layer DTOs.

Spec reference:
* tech-spec.md section 3.6 (Scoring Layer)
* tech-spec.md section 2.2 (decisions.decision_reason JSONB shape)
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ImpactLevel = Literal["LOW", "MEDIUM", "HIGH"]


class ShapFactor(BaseModel):
    """Single feature contribution slice from a SHAP explanation."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    framework: str = Field(
        ...,
        description="Origin dimension, e.g. '5C:Capacity', '7P:Personality'",
    )
    impact: ImpactLevel
    contribution: float = Field(
        ..., description="Signed SHAP value (negative reduces PD, positive increases)."
    )
    description: str = ""


class ScoreResult(BaseModel):
    """Output of :class:`LightGBMPredictor.predict`."""

    model_config = ConfigDict(extra="forbid")

    pd_score: float = Field(..., ge=0.0, le=1.0, description="Probability of default.")
    credit_score: int = Field(..., ge=300, le=850)
    model_version: str
    shap_top_positive: list[ShapFactor] = Field(default_factory=list)
    shap_top_negative: list[ShapFactor] = Field(default_factory=list)
    is_thinfile: bool = False
    inference_duration_ms: int = 0

    @property
    def priority_score(self) -> float:
        """Distance from the band-C / band-D threshold (used by review queue)."""
        return abs(self.pd_score - 0.20)

    def to_audit_dict(self) -> dict:
        return {
            "pd_score": self.pd_score,
            "credit_score": self.credit_score,
            "model_version": self.model_version,
            "is_thinfile": self.is_thinfile,
            "shap_top_positive": [f.feature for f in self.shap_top_positive],
            "shap_top_negative": [f.feature for f in self.shap_top_negative],
            "inference_duration_ms": self.inference_duration_ms,
        }


__all__ = ["ImpactLevel", "ScoreResult", "ShapFactor"]
