"""Tests for ``cae.scoring.thinfile.ThinFilePredictor``."""
from __future__ import annotations

import pytest

from cae.scoring.schemas import ScoreResult
from cae.scoring.thinfile import THIN_FILE_MODEL_VERSION, ThinFilePredictor
from tests.fixtures.scoring import make_thin_file_vector


@pytest.mark.asyncio
async def test_thinfile_returns_score_result_marked_thinfile():
    fv = await make_thin_file_vector()
    predictor = ThinFilePredictor()
    result = await predictor.predict(fv)
    assert isinstance(result, ScoreResult)
    assert result.is_thinfile is True
    assert result.model_version == THIN_FILE_MODEL_VERSION
    assert 0.0 <= result.pd_score <= 1.0
    assert 300 <= result.credit_score <= 850


@pytest.mark.asyncio
async def test_thinfile_higher_dti_yields_higher_pd():
    """Sanity-check the heuristic: pushing DTI up should raise PD."""
    from decimal import Decimal

    low_dti = await make_thin_file_vector(
        finansial={
            "penghasilan_bulanan": Decimal("30000000"),
            "penghasilan_pasangan": Decimal("0"),
            "cicilan_lain_bulanan": Decimal("0"),
        }
    )
    high_dti = await make_thin_file_vector(
        finansial={
            "penghasilan_bulanan": Decimal("5000000"),
            "penghasilan_pasangan": Decimal("0"),
            "cicilan_lain_bulanan": Decimal("2500000"),
        }
    )
    predictor = ThinFilePredictor()
    low_score = await predictor.predict(low_dti)
    high_score = await predictor.predict(high_dti)
    assert high_score.pd_score > low_score.pd_score


@pytest.mark.asyncio
async def test_thinfile_explanation_contains_drivers():
    fv = await make_thin_file_vector()
    predictor = ThinFilePredictor()
    result = await predictor.predict(fv)
    # At least one positive or negative driver should be reported.
    assert (result.shap_top_positive or result.shap_top_negative)
    for factor in result.shap_top_positive + result.shap_top_negative:
        assert factor.contribution != 0
