"""Tests for ``cae.decision.policy``.

Covers:
* Threshold mapping per band for full-file and thin-file profiles.
* Boundary handling at exact threshold values (strict `<` everywhere).
* Conditions builder for Band B (DP floor + tenor cap + approved amount).
* Hard-reject helpers and explanation backfill from SHAP factors.
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from cae.decision.policy import (
    DecisionPolicy,
    apply_decision_policy,
    build_hard_reject_decision,
    derive_band_b_conditions,
    load_policy,
)
from cae.features.schema import FeatureVector
from cae.rules.contracts import RuleEvalResult
from cae.scoring.schemas import ScoreResult, ShapFactor
from tests.fixtures.credit import make_credit_apply_request


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def policy() -> DecisionPolicy:
    return DecisionPolicy.from_yaml()


def _baseline_fv(*, is_thinfile: bool = False, dti_ratio: float = 0.30) -> FeatureVector:
    """Synthesise a FeatureVector with all required fields populated.

    The decision policy reads a small subset (`is_thinfile`, `dti_ratio`),
    so the rest can take constant safe defaults.
    """
    return FeatureVector(
        # Character (None for thin-file, populated otherwise)
        credit_history_score=None if is_thinfile else 800,
        payment_behavior_index=None if is_thinfile else 0.95,
        on_time_payment_ratio_12m=None if is_thinfile else 0.98,
        worst_dpd_12m=None if is_thinfile else 0,
        active_facilities_count=None if is_thinfile else 1,
        slik_kolektibilitas=None if is_thinfile else 1,
        # Capacity
        dti_ratio=dti_ratio,
        disposable_income=8_000_000.0,
        income_stability_score=0.80,
        monthly_installment_amount=3_500_000.0,
        income_to_installment_ratio=5.5,
        # Capital
        dp_ratio=0.30,
        dp_amount=63_000_000.0,
        net_worth_proxy=2.0e8,
        home_ownership_score=1.0,
        # Collateral
        ltv_ratio=0.70,
        vehicle_age_years=2,
        vehicle_age_score=0.88,
        vehicle_depreciation_rate=0.08,
        vehicle_market_value=210_000_000.0,
        # Condition
        employment_stability_score=0.70,
        employment_type_encoded=3,
        tenure_months=48,
        economic_segment_index=0.85,
        geographic_risk_score=0.30,
        industry_risk_score=0.30,
        # 7P enrichment
        personality_dependents_count=2,
        purpose_encoded=1,
        prospect_income_growth=0.07,
        protection_insurance_score=0.55,
        # Meta
        is_thinfile=is_thinfile,
        feature_completeness_pct=0.80 if is_thinfile else 1.0,
    )


def _score(pd: float, *, is_thinfile: bool = False) -> ScoreResult:
    return ScoreResult(
        pd_score=pd,
        credit_score=int(max(300, min(850, round(850 - pd * 550)))),
        model_version="lgbm-test",
        shap_top_positive=[
            ShapFactor(
                feature="dti_ratio",
                framework="5C:Capacity",
                impact="MEDIUM",
                contribution=0.05,
                description="dti_ratio menambah probabilitas default.",
            )
        ],
        shap_top_negative=[
            ShapFactor(
                feature="home_ownership_score",
                framework="5C:Capital",
                impact="HIGH",
                contribution=-0.15,
                description="home_ownership_score menurunkan probabilitas default.",
            )
        ],
        is_thinfile=is_thinfile,
        inference_duration_ms=4,
    )


# ---------------------------------------------------------------------------
# Threshold mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pd,expected_outcome,expected_band",
    [
        (0.0001, "auto_approve", "A"),
        (0.0499, "auto_approve", "A"),
        (0.0500, "auto_approve_conditional", "B"),
        (0.1499, "auto_approve_conditional", "B"),
        (0.1500, "refer_review", "C"),
        (0.2999, "refer_review", "C"),
        (0.3000, "auto_reject_score", "D"),
        (0.9999, "auto_reject_score", "D"),
    ],
)
def test_full_file_threshold_mapping(policy, pd, expected_outcome, expected_band):
    fv = _baseline_fv()
    record = apply_decision_policy(_score(pd), fv, make_credit_apply_request(), policy.config)
    assert record.outcome == expected_outcome
    assert record.band == expected_band
    assert record.threshold_version == policy.version


@pytest.mark.parametrize(
    "pd,expected_outcome,expected_band",
    [
        (0.0999, "auto_approve", "A"),
        (0.1000, "auto_approve_conditional", "B"),
        (0.1999, "auto_approve_conditional", "B"),
        (0.2000, "refer_review", "C"),
        (0.2499, "refer_review", "C"),
        (0.2500, "auto_reject_score", "D"),
    ],
)
def test_thin_file_threshold_mapping(policy, pd, expected_outcome, expected_band):
    fv = _baseline_fv(is_thinfile=True)
    record = apply_decision_policy(
        _score(pd, is_thinfile=True), fv, make_credit_apply_request(), policy.config
    )
    assert record.outcome == expected_outcome
    assert record.band == expected_band
    assert record.is_thinfile is True


def test_thin_file_threshold_is_tighter_than_full_file(policy):
    """5pp tighter band_b for thin-file applicants (spec FR-08)."""
    full = policy.config.thresholds_for(is_thinfile=False)
    thin = policy.config.thresholds_for(is_thinfile=True)
    assert thin.band_b == pytest.approx(full.band_b + 0.05)


# ---------------------------------------------------------------------------
# Band B conditions builder
# ---------------------------------------------------------------------------


def test_band_b_conditions_force_dp_when_below_threshold(policy):
    fv = _baseline_fv()
    request = make_credit_apply_request(
        kendaraan={"harga": Decimal("200000000")},
        kredit={"dp_amount": Decimal("20000000")},  # 10% -> below 25% floor
    )
    conditions = derive_band_b_conditions(fv, request, policy.config.band_b_conditions)
    assert conditions["min_dp_pct"] == 0.25
    # approved = harga * (1 - 0.25) = 150_000_000
    assert conditions["approved_amount"] == 150_000_000.0


def test_band_b_conditions_no_dp_floor_when_above_threshold(policy):
    fv = _baseline_fv()
    request = make_credit_apply_request(
        kendaraan={"harga": Decimal("200000000")},
        kredit={"dp_amount": Decimal("60000000")},  # 30% > 25% floor
    )
    conditions = derive_band_b_conditions(fv, request, policy.config.band_b_conditions)
    assert "min_dp_pct" not in conditions
    # approved = harga * (1 - 0.30) = 140_000_000
    assert conditions["approved_amount"] == 140_000_000.0


def test_band_b_conditions_caps_tenor_when_long_with_high_dti(policy):
    fv = _baseline_fv(dti_ratio=0.50)
    request = make_credit_apply_request(
        kendaraan={"harga": Decimal("200000000")},
        kredit={"dp_amount": Decimal("60000000"), "tenor_bulan": 60},
    )
    conditions = derive_band_b_conditions(fv, request, policy.config.band_b_conditions)
    assert conditions["max_tenor_months"] == 48


def test_band_b_conditions_does_not_cap_tenor_when_dti_low(policy):
    fv = _baseline_fv(dti_ratio=0.30)
    request = make_credit_apply_request(
        kendaraan={"harga": Decimal("200000000")},
        kredit={"dp_amount": Decimal("60000000"), "tenor_bulan": 60},
    )
    conditions = derive_band_b_conditions(fv, request, policy.config.band_b_conditions)
    assert "max_tenor_months" not in conditions


# ---------------------------------------------------------------------------
# Hard-reject helper
# ---------------------------------------------------------------------------


def test_build_hard_reject_decision_from_failed_rule_result():
    rule_result = RuleEvalResult(
        rule_id="R04",
        rule_name="Debt-to-Income Threshold Limit",
        framework="Hard Policy",
        severity="hard_reject",
        passed=False,
        reason_id="DTI_TOO_HIGH",
        details={"dti_ratio": "0.78"},
    )
    record = build_hard_reject_decision(rule_result, threshold_version="2026.05.01")
    assert record.outcome == "auto_reject_rule"
    assert record.band is None
    assert record.pd_score is None
    assert record.credit_score is None
    assert record.decision_reason.rejected_by_rule == "R04"
    assert record.decision_reason.reason_id == "DTI_TOO_HIGH"
    assert record.decision_reason.reason_id_human is not None
    assert "DTI" in record.decision_reason.reason_id_human or "cicilan" in record.decision_reason.reason_id_human.lower()


def test_build_hard_reject_decision_rejects_passed_rule():
    rule_result = RuleEvalResult(
        rule_id="R01",
        passed=True,
        reason_id=None,
        details={},
    )
    with pytest.raises(ValueError):
        build_hard_reject_decision(rule_result)


# ---------------------------------------------------------------------------
# Explanation propagation
# ---------------------------------------------------------------------------


def test_apply_decision_policy_propagates_shap_factors(policy):
    fv = _baseline_fv()
    record = apply_decision_policy(
        _score(0.10), fv, make_credit_apply_request(), policy.config
    )
    assert record.outcome == "auto_approve_conditional"
    assert len(record.decision_reason.positive_factors) == 1
    assert record.decision_reason.positive_factors[0]["feature"] == "dti_ratio"
    assert len(record.decision_reason.negative_factors) == 1
    assert record.decision_reason.negative_factors[0]["feature"] == "home_ownership_score"


# ---------------------------------------------------------------------------
# YAML loader sanity
# ---------------------------------------------------------------------------


def test_load_policy_returns_versioned_config():
    cfg = load_policy()
    assert cfg.version
    assert "full_file" in cfg.thresholds
    assert "thin_file" in cfg.thresholds
