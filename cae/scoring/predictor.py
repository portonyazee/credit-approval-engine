"""LightGBM async predictor with SHAP explanation extraction.

Spec reference: tech-spec.md section 3.6 (Scoring Layer).

The predictor is intentionally lightweight - it does not own the model
artefact, the :class:`ModelLoader` does. We accept a :class:`LoadedModel`
and the per-request :class:`FeatureVector`, do the LightGBM inference on
the event loop (it is microseconds), and offload the SHAP computation to
``asyncio.to_thread`` so the SHAP TreeExplainer doesn't stall the loop.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np

from cae.core.exceptions import ModelLoadException
from cae.core.logging import get_logger
from cae.features.schema import FeatureVector
from cae.scoring.feature_order import ACTIVE_FEATURE_NAMES
from cae.scoring.model_loader import LoadedModel
from cae.scoring.schemas import ScoreResult, ShapFactor

logger = get_logger(__name__)

# Maximum number of factors to surface in the audit log + API explanation.
TOP_K_FACTORS = 3


# ---------------------------------------------------------------------------
# Feature framework metadata (drives SHAP grouping)
# ---------------------------------------------------------------------------


_FRAMEWORK_BY_FEATURE: dict[str, str] = {
    # Character (5C)
    "credit_history_score": "5C:Character",
    "payment_behavior_index": "5C:Character",
    "on_time_payment_ratio_12m": "5C:Character",
    "worst_dpd_12m": "5C:Character",
    "active_facilities_count": "5C:Character",
    "slik_kolektibilitas": "5C:Character",
    # Capacity
    "dti_ratio": "5C:Capacity",
    "disposable_income": "5C:Capacity",
    "income_stability_score": "5C:Capacity",
    "monthly_installment_amount": "5C:Capacity",
    "income_to_installment_ratio": "5C:Capacity",
    # Capital
    "dp_ratio": "5C:Capital",
    "dp_amount": "5C:Capital",
    "net_worth_proxy": "5C:Capital",
    "home_ownership_score": "5C:Capital",
    # Collateral
    "ltv_ratio": "5C:Collateral",
    "vehicle_age_years": "5C:Collateral",
    "vehicle_age_score": "5C:Collateral",
    "vehicle_depreciation_rate": "5C:Collateral",
    "vehicle_market_value": "5C:Collateral",
    # Condition
    "employment_stability_score": "5C:Condition",
    "employment_type_encoded": "5C:Condition",
    "tenure_months": "5C:Condition",
    "economic_segment_index": "5C:Condition",
    "geographic_risk_score": "5C:Condition",
    "industry_risk_score": "5C:Condition",
    # 7P enrichment
    "personality_dependents_count": "7P:Personality",
    "purpose_encoded": "7P:Purpose",
    "prospect_income_growth": "7P:Prospect",
    "protection_insurance_score": "7P:Protection",
}


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LightGBMPredictor:
    """Async PD predictor backed by a LightGBM Booster + SHAP TreeExplainer."""

    model: LoadedModel
    feature_names: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if self.model is None:
            raise ModelLoadException("LightGBMPredictor requires a loaded model")
        self.feature_names = self.model.feature_names

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def predict(self, fv: FeatureVector) -> ScoreResult:
        """Run inference + SHAP explanation. Latency budget ~50 ms (spec 1.4)."""
        start = time.perf_counter()
        x_input = self._fv_to_array(fv)

        # LightGBM ``predict`` is synchronous but cheap (microseconds for a
        # single row); keeping it on the event loop avoids thread switches.
        pd_score_arr = self.model.booster.predict(x_input)
        pd_score = float(np.clip(np.asarray(pd_score_arr).ravel()[0], 0.0, 1.0))

        credit_score = self._pd_to_credit_score(pd_score)

        # SHAP can take milliseconds for tree models; offload to a worker
        # thread so the FastAPI event loop stays responsive (spec 3.6).
        shap_values = await asyncio.to_thread(
            self.model.explainer.shap_values, x_input
        )
        positive, negative = self._extract_top_factors(shap_values, k=TOP_K_FACTORS)

        duration_ms = int((time.perf_counter() - start) * 1000)
        return ScoreResult(
            pd_score=pd_score,
            credit_score=credit_score,
            model_version=self.model.version,
            shap_top_positive=positive,
            shap_top_negative=negative,
            is_thinfile=fv.is_thinfile,
            inference_duration_ms=duration_ms,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _fv_to_array(self, fv: FeatureVector) -> np.ndarray:
        """Convert a :class:`FeatureVector` to the row vector LightGBM expects."""
        payload = fv.model_dump(mode="python")
        row = [payload.get(name, np.nan) for name in self.feature_names]
        # ``None`` -> NaN so LightGBM's missing-value handling kicks in.
        row = [np.nan if v is None else float(v) for v in row]
        return np.array(row, dtype=np.float64).reshape(1, -1)

    @staticmethod
    def _pd_to_credit_score(pd_score: float) -> int:
        """Linear mapping ``score = 850 - pd*550`` clipped to [300, 850]."""
        raw = 850 - (pd_score * 550)
        return int(max(300, min(850, round(raw))))

    def _extract_top_factors(
        self,
        shap_values: np.ndarray | list[np.ndarray],
        k: int,
    ) -> tuple[list[ShapFactor], list[ShapFactor]]:
        """Return (top_positive_drivers, top_negative_drivers).

        Positive contribution increases PD (risk-up), negative contribution
        decreases PD (risk-down). The audit log uses these to build the
        explanation payload (spec 2.2).
        """
        # SHAP TreeExplainer returns:
        #   * ndarray (n, m) for binary objective trained directly on probas, or
        #   * list[ndarray] (one per class) when using the legacy API.
        if isinstance(shap_values, list):
            # Take the positive class contributions for the binary task.
            arr = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            arr = shap_values

        contributions = np.asarray(arr).reshape(-1)
        if contributions.size != len(self.feature_names):
            logger.warning(
                "shap_shape_unexpected",
                got=contributions.size,
                expected=len(self.feature_names),
            )
            return [], []

        # Sort descending by absolute contribution; split by sign.
        idx_sorted = np.argsort(-np.abs(contributions))
        positives: list[ShapFactor] = []
        negatives: list[ShapFactor] = []
        for idx in idx_sorted:
            value = float(contributions[idx])
            if value == 0:
                continue
            feature = self.feature_names[idx]
            factor = ShapFactor(
                feature=feature,
                framework=_FRAMEWORK_BY_FEATURE.get(feature, "unknown"),
                impact=_classify_impact(value),
                contribution=round(value, 6),
                description=_describe(feature, value),
            )
            target = positives if value > 0 else negatives
            if len(target) < k:
                target.append(factor)
            if len(positives) >= k and len(negatives) >= k:
                break
        return positives, negatives


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _classify_impact(contribution: float) -> str:
    abs_v = abs(contribution)
    if abs_v >= 0.10:
        return "HIGH"
    if abs_v >= 0.03:
        return "MEDIUM"
    return "LOW"


def _describe(feature: str, contribution: float) -> str:
    direction = (
        "menambah probabilitas default" if contribution > 0 else "menurunkan probabilitas default"
    )
    return f"Fitur {feature} {direction} (SHAP {contribution:+.4f})."


__all__ = ["TOP_K_FACTORS", "LightGBMPredictor"]
