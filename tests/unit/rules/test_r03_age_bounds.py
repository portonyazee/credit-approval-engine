"""Unit tests for R03 AgeBoundsEvaluator."""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from cae.rules.evaluators.age_bounds import AgeBoundsEvaluator
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import make_rule_context


def _dob_for_age(years: int) -> date:
    today = date.today()
    return today.replace(year=today.year - years) - timedelta(days=1)


@pytest.mark.asyncio
async def test_r03_passes_for_typical_30yo_with_48_month_tenor():
    req = make_credit_apply_request(
        applicant={"tanggal_lahir": _dob_for_age(30)},
        kredit={"tenor_bulan": 48},
    )
    result = await AgeBoundsEvaluator().evaluate(
        req, make_rule_context(), params={}
    )
    assert result.passed is True
    assert result.details["age_now"] == 30


@pytest.mark.asyncio
async def test_r03_fails_when_below_minimum_age():
    req = make_credit_apply_request(
        applicant={"tanggal_lahir": _dob_for_age(20)},
    )
    result = await AgeBoundsEvaluator().evaluate(
        req, make_rule_context(), params={"min_age": 21}
    )
    assert result.passed is False
    assert result.reason_id == "AGE_OUT_OF_RANGE"
    assert result.details["violation"] == "below_min_age"


@pytest.mark.asyncio
async def test_r03_fails_when_age_at_tenor_end_exceeds_cap():
    # 60yo + 72mo tenor -> 66 at end, cap is 65.
    req = make_credit_apply_request(
        applicant={"tanggal_lahir": _dob_for_age(60)},
        kredit={"tenor_bulan": 72},
    )
    result = await AgeBoundsEvaluator().evaluate(
        req, make_rule_context(), params={"min_age": 21, "max_age_at_tenor_end": 65}
    )
    assert result.passed is False
    assert result.details["violation"] == "exceeds_max_age_at_tenor_end"


@pytest.mark.asyncio
async def test_r03_passes_at_max_age_boundary():
    # 60yo + 60mo tenor -> exactly 65 at end, still within cap.
    req = make_credit_apply_request(
        applicant={"tanggal_lahir": _dob_for_age(60)},
        kredit={"tenor_bulan": 60},
    )
    result = await AgeBoundsEvaluator().evaluate(
        req, make_rule_context(), params={"min_age": 21, "max_age_at_tenor_end": 65}
    )
    assert result.passed is True
