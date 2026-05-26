"""Unit tests for R07 TenorRestrictionsEvaluator."""
from __future__ import annotations

import pytest

from cae.rules.evaluators.tenor_restrictions import TenorRestrictionsEvaluator
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import make_rule_context

PARAMS = {"max_tenor_baru_months": 72, "max_tenor_bekas_months": 60}


@pytest.mark.parametrize(
    "kondisi,tenor,expected_pass",
    [
        ("BARU", 72, True),   # boundary
        ("BARU", 73, False),
        ("BEKAS", 60, True),  # boundary
        ("BEKAS", 72, False),
    ],
)
@pytest.mark.asyncio
async def test_r07_tenor_per_kondisi(kondisi, tenor, expected_pass):
    req = make_credit_apply_request(
        kendaraan={"kondisi": kondisi},
        kredit={"tenor_bulan": tenor},
    )
    result = await TenorRestrictionsEvaluator().evaluate(
        req, make_rule_context(), PARAMS
    )
    assert result.passed is expected_pass
    if not expected_pass:
        assert result.reason_id == "TENOR_EXCEEDED"
        assert result.details["violation"] == "tenor_above_limit"
