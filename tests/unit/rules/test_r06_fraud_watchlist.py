"""Unit tests for R06 FraudWatchlistEvaluator."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from cae.rules.evaluators.fraud_watchlist import FraudWatchlistEvaluator
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import FakeAsyncSession, make_rule_context


@pytest.mark.asyncio
async def test_r06_passes_when_no_match():
    db = FakeAsyncSession().add_rows([])
    ctx = make_rule_context(db=db)
    result = await FraudWatchlistEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.passed is True


@pytest.mark.asyncio
async def test_r06_fails_when_high_risk_match():
    db = FakeAsyncSession().add_rows(
        [
            {
                "id": "wl-1",
                "fraud_type": "identity_theft",
                "risk_level": "HIGH",
                "reported_at": datetime.now(tz=timezone.utc),
            }
        ]
    )
    ctx = make_rule_context(db=db)
    result = await FraudWatchlistEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.passed is False
    assert result.reason_id == "FRAUD_FLAGGED"
    assert result.details["risk_level"] == "HIGH"
    assert result.details["match_count"] == 1


@pytest.mark.asyncio
async def test_r06_picks_critical_over_high_when_multiple_matches():
    db = FakeAsyncSession().add_rows(
        [
            {
                "id": "wl-2",
                "fraud_type": "fake_income",
                "risk_level": "HIGH",
                "reported_at": datetime.now(tz=timezone.utc),
            },
            {
                "id": "wl-3",
                "fraud_type": "syndicate",
                "risk_level": "CRITICAL",
                "reported_at": datetime.now(tz=timezone.utc),
            },
        ]
    )
    ctx = make_rule_context(db=db)
    result = await FraudWatchlistEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.passed is False
    assert result.details["risk_level"] == "CRITICAL"
    assert result.details["match_count"] == 2
