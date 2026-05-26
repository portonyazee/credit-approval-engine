"""Unit tests for R04 DtiThresholdEvaluator."""
from __future__ import annotations

from decimal import Decimal

import pytest

from cae.rules.evaluators.dti_threshold import DtiThresholdEvaluator
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import make_rule_context

PARAMS = {
    "min_monthly_income_idr": 3_000_000,
    "max_dti_ratio": 0.60,
    "installment_multiplier": "1.4",
}


@pytest.mark.asyncio
async def test_r04_passes_for_healthy_dti():
    # Income 20M, principal 147M / 48mo * 1.4 = 4.29M; DTI ~ (1.5M + 4.29M)/20M = 0.29
    req = make_credit_apply_request()
    result = await DtiThresholdEvaluator().evaluate(req, make_rule_context(), PARAMS)
    assert result.passed is True
    assert Decimal(result.details["dti_ratio"]) < Decimal("0.60")


@pytest.mark.asyncio
async def test_r04_fails_when_income_below_minimum():
    req = make_credit_apply_request(
        finansial={
            "penghasilan_bulanan": Decimal("2000000"),
            "penghasilan_pasangan": Decimal("0"),
        }
    )
    result = await DtiThresholdEvaluator().evaluate(req, make_rule_context(), PARAMS)
    assert result.passed is False
    assert result.reason_id == "DTI_TOO_HIGH"
    assert result.details["violation"] == "income_below_minimum"


@pytest.mark.asyncio
async def test_r04_fails_when_dti_above_threshold():
    # Force DTI > 0.60: income 5M, pokok 200M / 12mo * 1.4 = ~23.3M
    req = make_credit_apply_request(
        finansial={
            "penghasilan_bulanan": Decimal("5000000"),
            "penghasilan_pasangan": Decimal("0"),
            "cicilan_lain_bulanan": Decimal("0"),
        },
        kendaraan={"harga": Decimal("220000000")},
        kredit={"dp_amount": Decimal("20000000"), "tenor_bulan": 12},
    )
    result = await DtiThresholdEvaluator().evaluate(req, make_rule_context(), PARAMS)
    assert result.passed is False
    assert result.details["violation"] == "dti_above_threshold"
    assert Decimal(result.details["dti_ratio"]) > Decimal("0.60")


@pytest.mark.asyncio
async def test_r04_includes_full_calculation_details():
    req = make_credit_apply_request()
    result = await DtiThresholdEvaluator().evaluate(req, make_rule_context(), PARAMS)
    keys = result.details.keys()
    for expected in {
        "income_total",
        "existing_obligations",
        "new_installment_estimate",
        "dti_ratio",
        "max_dti_ratio",
        "installment_multiplier",
    }:
        assert expected in keys
