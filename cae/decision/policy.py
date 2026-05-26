"""Decision policy: PD score -> Risk Band -> Decision outcome.

Spec reference: tech-spec.md section 3.7.

The mapping itself is a small piece of code; the interesting parts are:

* Threshold values come from ``policy.yaml`` (owned by Risk Management,
  not Engineering).
* Thin-file applicants get a tighter threshold band (-5 percentage points
  per spec FR-08).
* Band B (auto-approve conditional) derives mitigations from the request
  (DP floor, max tenor) so the LOS knows what to renegotiate.
* The function returns a :class:`DecisionRecord` ready for persistence.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cae.core.exceptions import RuleRejectException
from cae.core.logging import get_logger
from cae.decision.schemas import (
    DecisionExplanation,
    DecisionOutcome,
    DecisionRecord,
    RiskBand,
)
from cae.features.schema import FeatureVector
from cae.rules.contracts import RuleEvalResult
from cae.schemas.credit import CreditApplyRequest
from cae.scoring.schemas import ScoreResult, ShapFactor

logger = get_logger(__name__)

DEFAULT_POLICY_PATH = Path(__file__).parent / "policy.yaml"


# ---------------------------------------------------------------------------
# Threshold config schema
# ---------------------------------------------------------------------------


class _Thresholds(BaseModel):
    band_b: float = Field(..., ge=0.0, le=1.0)
    band_c: float = Field(..., ge=0.0, le=1.0)
    band_d: float = Field(..., ge=0.0, le=1.0)


class _MaxTenorRule(BaseModel):
    tenor_months_threshold: int = Field(..., ge=1)
    dti_ratio_threshold: float = Field(..., ge=0.0, le=1.0)
    enforced_max_tenor_months: int = Field(..., ge=1)


class _BandBConditions(BaseModel):
    min_dp_pct_when_dp_below: float = Field(..., ge=0.0, le=1.0)
    enforced_min_dp_pct: float = Field(..., ge=0.0, le=1.0)
    max_tenor_when_long_tenor_high_dti: _MaxTenorRule


class PolicyConfig(BaseModel):
    """Top-level shape of ``policy.yaml``."""

    model_config = ConfigDict(extra="forbid")

    version: str
    thresholds: dict[str, _Thresholds]
    band_b_conditions: _BandBConditions

    def thresholds_for(self, *, is_thinfile: bool) -> _Thresholds:
        key = "thin_file" if is_thinfile else "full_file"
        if key not in self.thresholds:
            raise ValueError(f"Policy missing threshold profile {key!r}")
        return self.thresholds[key]


def load_policy(path: Path | None = None) -> PolicyConfig:
    """Parse + validate ``policy.yaml``."""
    p = path or DEFAULT_POLICY_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return PolicyConfig.model_validate(raw)


# ---------------------------------------------------------------------------
# Engine-level container so callers can pass policy + helpers through DI.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DecisionPolicy:
    """Wraps the loaded policy config and exposes the public mapping API."""

    config: PolicyConfig

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> "DecisionPolicy":
        return cls(load_policy(path))

    @property
    def version(self) -> str:
        return self.config.version

    def apply(
        self,
        score: ScoreResult,
        fv: FeatureVector,
        request: CreditApplyRequest,
    ) -> DecisionRecord:
        """Map (score, feature vector, request) -> DecisionRecord."""
        return apply_decision_policy(score, fv, request, self.config)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def apply_decision_policy(
    score: ScoreResult,
    fv: FeatureVector,
    request: CreditApplyRequest,
    policy: PolicyConfig,
) -> DecisionRecord:
    """Determine outcome + band + conditions from the model output."""
    thresholds = policy.thresholds_for(is_thinfile=fv.is_thinfile)
    pd = float(score.pd_score)

    if pd < thresholds.band_b:
        outcome: DecisionOutcome = "auto_approve"
        band: RiskBand = "A"
        conditions: dict[str, Any] = {}
    elif pd < thresholds.band_c:
        outcome = "auto_approve_conditional"
        band = "B"
        conditions = derive_band_b_conditions(fv, request, policy.band_b_conditions)
    elif pd < thresholds.band_d:
        outcome = "refer_review"
        band = "C"
        conditions = {}
    else:
        outcome = "auto_reject_score"
        band = "D"
        conditions = {}

    explanation = _build_explanation(score)
    return DecisionRecord(
        outcome=outcome,
        band=band,
        pd_score=round(pd, 4),
        credit_score=score.credit_score,
        model_version=score.model_version,
        decision_reason=explanation,
        conditions=conditions,
        is_thinfile=fv.is_thinfile,
        threshold_version=policy.version,
    )


def build_hard_reject_decision(
    rule_result: RuleEvalResult,
    threshold_version: str | None = None,
) -> DecisionRecord:
    """Build a :class:`DecisionRecord` from a deterministic rule rejection."""
    if rule_result.passed:
        raise ValueError(
            "build_hard_reject_decision requires a failed RuleEvalResult"
        )

    explanation = DecisionExplanation(
        rejected_by_rule=rule_result.rule_id,
        rule_name=rule_result.rule_name,
        reason_id=rule_result.reason_id,
        reason_id_human=_humanize(rule_result.reason_id),
        framework=rule_result.framework,
    )
    return DecisionRecord(
        outcome="auto_reject_rule",
        band=None,
        pd_score=None,
        credit_score=None,
        model_version=None,
        decision_reason=explanation,
        conditions={},
        is_thinfile=False,
        threshold_version=threshold_version,
    )


def derive_band_b_conditions(
    fv: FeatureVector,
    request: CreditApplyRequest,
    config: _BandBConditions,
) -> dict[str, Any]:
    """Translate Band B mitigations into a serialisable conditions dict."""
    conditions: dict[str, Any] = {}

    # 1) DP floor enforcement.
    requested_dp_ratio = float(request.dp_ratio)
    dp_threshold = config.min_dp_pct_when_dp_below
    if requested_dp_ratio < dp_threshold:
        conditions["min_dp_pct"] = round(config.enforced_min_dp_pct, 4)

    # 2) Tenor cap when DTI is moderately high and tenor long.
    tenor_rule = config.max_tenor_when_long_tenor_high_dti
    if (
        request.kredit.tenor_bulan > tenor_rule.tenor_months_threshold
        and fv.dti_ratio > tenor_rule.dti_ratio_threshold
    ):
        conditions["max_tenor_months"] = tenor_rule.enforced_max_tenor_months

    # 3) Effective approved amount given the (possibly overridden) DP.
    effective_dp_ratio = max(
        Decimal(str(conditions.get("min_dp_pct", requested_dp_ratio))),
        Decimal(str(requested_dp_ratio)),
    )
    harga = request.kendaraan.harga
    approved_amount = (harga * (Decimal("1") - effective_dp_ratio)).quantize(
        Decimal("0.01")
    )
    conditions["approved_amount"] = float(approved_amount)
    return conditions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_explanation(score: ScoreResult) -> DecisionExplanation:
    return DecisionExplanation(
        positive_factors=[_factor_to_dict(f) for f in score.shap_top_positive],
        negative_factors=[_factor_to_dict(f) for f in score.shap_top_negative],
    )


def _factor_to_dict(factor: ShapFactor) -> dict[str, Any]:
    return {
        "feature": factor.feature,
        "framework": factor.framework,
        "impact": factor.impact,
        "contribution": factor.contribution,
        "description": factor.description,
    }


_REASON_ID_HUMAN: dict[str, str] = {
    "NIK_BLACKLISTED": "NIK pemohon ditemukan pada daftar cekal internal atau memiliki kolektibilitas 5 di SLIK.",
    "DUPLICATE_APPLICATION": "Pengajuan duplikasi terdeteksi dalam jendela pelindung idempotensi.",
    "AGE_OUT_OF_RANGE": "Usia pemohon di luar rentang yang diizinkan untuk produk pembiayaan.",
    "DTI_TOO_HIGH": "Rasio total pengeluaran cicilan bulanan pemohon melebihi ambang batas.",
    "LTV_EXCEEDED": "Loan-to-Value melampaui ambang batas yang diizinkan untuk kondisi unit.",
    "FRAUD_FLAGGED": "Pemohon teridentifikasi pada watchlist fraud internal.",
    "TENOR_EXCEEDED": "Tenor yang diajukan melebihi batas maksimum untuk kondisi unit.",
    "EVALUATOR_ERROR": "Terjadi galat internal saat evaluasi aturan; ditandai untuk peninjauan.",
}


def _humanize(reason_id: str | None) -> str | None:
    if reason_id is None:
        return None
    return _REASON_ID_HUMAN.get(reason_id, reason_id)


# ---------------------------------------------------------------------------
# Convenience: convert a RuleRejectException to a DecisionRecord without
# importing the exception in the pipeline orchestrator.
# ---------------------------------------------------------------------------


def from_rule_reject_exception(
    exc: RuleRejectException,
    threshold_version: str | None = None,
) -> DecisionRecord:
    explanation = DecisionExplanation(
        rejected_by_rule=exc.rule_id,
        reason_id=exc.reason_id,
        reason_id_human=_humanize(exc.reason_id),
        framework="Hard Policy",
    )
    return DecisionRecord(
        outcome="auto_reject_rule",
        band=None,
        pd_score=None,
        credit_score=None,
        model_version=None,
        decision_reason=explanation,
        conditions={},
        is_thinfile=False,
        threshold_version=threshold_version,
    )


__all__ = [
    "DEFAULT_POLICY_PATH",
    "DecisionPolicy",
    "PolicyConfig",
    "apply_decision_policy",
    "build_hard_reject_decision",
    "derive_band_b_conditions",
    "from_rule_reject_exception",
    "load_policy",
]
