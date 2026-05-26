"""Unit tests for R05 LtvBoundsEvaluator."""
from __future__ import annotations

from decimal import Decimal

import pytest

from cae.rules.evaluators.ltv_bounds import LtvBoundsEvaluator
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import make_rule_context

PARAMS = {"max_ltv_baru": 0.85, "max_ltv_bekas": 0.80}


@pytest.mark.parametrize(
    "kondisi,harga,dp,expected_pass",
    [
        ("BARU", "100000000", "15000000", True),   # LTV 0.85 - boundary
        ("BARU", "100000000", "10000000", False),  # LTV 0.90
        ("BEKAS", "100000000", "20000000", True),  # LTV 0.80 - boundary
        ("BEKAS", "100000000", "15000000", False), # LTV 0.85
    ],
)
@pytest.mark.asyncio
async def test_r05_ltv_threshold(kondisi, harga, dp, expected_pass):
    req = make_credit_apply_request(
        kendaraan={"kondisi": kondisi, "harga": Decimal(harga)},
        kredit={"dp_amount": Decimal(dp)},
    )
    result = await LtvBoundsEvaluator().evaluate(req, make_rule_context(), PARAMS)
    assert result.passed is expected_pass
    assert result.details["kondisi"] == kondisi
    if not expected_pass:
        assert result.reason_id == "LTV_EXCEEDED"
        assert result.details["violation"] == "ltv_above_threshold"
