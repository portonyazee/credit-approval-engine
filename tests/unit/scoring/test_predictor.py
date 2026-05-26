"""Tests for ``cae.scoring.predictor.LightGBMPredictor``."""
from __future__ import annotations

import asyncio

import pytest

from cae.scoring.model_loader import get_model_loader, reset_model_loader
from cae.scoring.predictor import TOP_K_FACTORS, LightGBMPredictor
from cae.scoring.schemas import ScoreResult, ShapFactor
from tests.fixtures.scoring import make_full_file_vector, make_thin_file_vector


@pytest.fixture(autouse=True)
def _reset_singleton():
    reset_model_loader()
    yield
    reset_model_loader()


@pytest.fixture
def predictor() -> LightGBMPredictor:
    model = get_model_loader().load_active()
    return LightGBMPredictor(model=model)


@pytest.mark.asyncio
async def test_predict_returns_valid_score_result(predictor: LightGBMPredictor):
    fv = await make_full_file_vector()
    result = await predictor.predict(fv)
    assert isinstance(result, ScoreResult)
    assert 0.0 <= result.pd_score <= 1.0
    assert 300 <= result.credit_score <= 850
    assert result.model_version  # non-empty
    assert result.is_thinfile is False
    assert result.inference_duration_ms >= 0


@pytest.mark.asyncio
async def test_predict_top_factors_capped(predictor: LightGBMPredictor):
    fv = await make_full_file_vector()
    result = await predictor.predict(fv)
    assert len(result.shap_top_positive) <= TOP_K_FACTORS
    assert len(result.shap_top_negative) <= TOP_K_FACTORS
    # All factors carry a framework label.
    for f in result.shap_top_positive + result.shap_top_negative:
        assert isinstance(f, ShapFactor)
        assert ":" in f.framework
        assert f.impact in {"LOW", "MEDIUM", "HIGH"}


@pytest.mark.asyncio
async def test_predict_handles_thinfile_vector(predictor: LightGBMPredictor):
    """Thin-file vectors have None character fields - LightGBM should still score them."""
    fv = await make_thin_file_vector()
    result = await predictor.predict(fv)
    assert 0.0 <= result.pd_score <= 1.0
    assert result.is_thinfile is True


@pytest.mark.asyncio
async def test_predict_credit_score_inverse_of_pd(predictor: LightGBMPredictor):
    """credit_score = clamp(850 - pd*550, 300, 850); higher PD => lower score."""
    fv = await make_full_file_vector()
    result = await predictor.predict(fv)
    expected = max(300, min(850, round(850 - result.pd_score * 550)))
    assert result.credit_score == expected


@pytest.mark.asyncio
async def test_predict_runs_concurrently_when_called_multiple_times(
    predictor: LightGBMPredictor,
):
    """Two predict() calls should overlap because SHAP runs in a thread."""
    fv = await make_full_file_vector()
    results = await asyncio.gather(
        predictor.predict(fv),
        predictor.predict(fv),
        predictor.predict(fv),
    )
    assert len(results) == 3
    assert all(r.pd_score == results[0].pd_score for r in results)
