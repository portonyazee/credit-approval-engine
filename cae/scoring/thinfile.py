"""Heuristic predictor for thin-file applicants and model-down fallback.

Spec reference:
* tech-spec.md section 1.5 (Failure Modes - LightGBM model unavailable
  falls back to rule-only / heuristic).
* tech-spec.md section 3.5 + 3.7 (Thin-file path tightens decision policy
  but the score still needs a value to feed into the matrix).

This module is purposefully simple and deterministic: a weighted sum of
risk drivers in [0, 1] mapped through a sigmoid to produce a PD score in
the same shape as :class:`LightGBMPredictor` output. SHAP explanations are
synthesised from the same weighted contributions so the audit/explanation
contract stays identical.
"""
from __future__ import annotations

import math
import time

from cae.core.logging import get_logger
from cae.features.schema import FeatureVector
from cae.scoring.predictor import _FRAMEWORK_BY_FEATURE, _classify_impact, _describe
from cae.scoring.schemas import ScoreResult, ShapFactor

logger = get_logger(__name__)

# Each tuple: (feature_name, weight). Positive weights push PD up.
_THIN_FILE_DRIVERS: list[tuple[str, float]] = [
    ("dti_ratio", 2.5),
    ("ltv_ratio", 1.8),
    ("vehicle_age_score", -1.0),  # higher is better -> negative weight
    ("home_ownership_score", -1.2),
    ("income_stability_score", -1.5),
    ("industry_risk_score", 0.8),
    ("geographic_risk_score", 0.5),
    ("dp_ratio", -1.0),
]

THIN_FILE_MODEL_VERSION = "thinfile-heuristic-v1"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class ThinFilePredictor:
    """Drop-in async predictor returning :class:`ScoreResult`."""

    def __init__(self, *, intercept: float = -0.5) -> None:
        self._intercept = intercept

    async def predict(self, fv: FeatureVector) -> ScoreResult:
        start = time.perf_counter()

        contributions: list[tuple[str, float]] = []
        score = self._intercept
        payload = fv.model_dump(mode="python")
        for feature, weight in _THIN_FILE_DRIVERS:
            raw = payload.get(feature)
            if raw is None:
                continue
            value = float(raw)
            contribution = weight * value
            contributions.append((feature, contribution))
            score += contribution

        pd_score = round(_sigmoid(score), 4)
        credit_score = int(max(300, min(850, round(850 - (pd_score * 550)))))

        contributions.sort(key=lambda pair: abs(pair[1]), reverse=True)
        top_positive: list[ShapFactor] = []
        top_negative: list[ShapFactor] = []
        for feature, contribution in contributions:
            factor = ShapFactor(
                feature=feature,
                framework=_FRAMEWORK_BY_FEATURE.get(feature, "unknown"),
                impact=_classify_impact(contribution),
                contribution=round(contribution, 6),
                description=_describe(feature, contribution),
            )
            target = top_positive if contribution > 0 else top_negative
            if len(target) < 3:
                target.append(factor)
            if len(top_positive) >= 3 and len(top_negative) >= 3:
                break

        duration_ms = int((time.perf_counter() - start) * 1000)
        result = ScoreResult(
            pd_score=pd_score,
            credit_score=credit_score,
            model_version=THIN_FILE_MODEL_VERSION,
            shap_top_positive=top_positive,
            shap_top_negative=top_negative,
            is_thinfile=True,
            inference_duration_ms=duration_ms,
        )
        logger.info(
            "thinfile_predictor_used",
            pd_score=pd_score,
            drivers=len(contributions),
        )
        return result


__all__ = ["THIN_FILE_MODEL_VERSION", "ThinFilePredictor"]
