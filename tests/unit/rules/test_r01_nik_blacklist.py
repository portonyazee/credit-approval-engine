"""Unit tests for R01 NikBlacklistEvaluator (pure functions, no live DB)."""
from __future__ import annotations

import pytest

from cae.rules.evaluators.nik_blacklist import NikBlacklistEvaluator
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import FakeAsyncSession, make_rule_context


@pytest.mark.asyncio
async def test_r01_passes_when_no_blacklist_and_no_slik_kol5():
    db = FakeAsyncSession().add_rows([])  # no blacklist row
    ctx = make_rule_context(db=db)
    result = await NikBlacklistEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.rule_id == "R01"
    assert result.passed is True
    assert result.reason_id is None


@pytest.mark.asyncio
async def test_r01_fails_when_internal_blacklist_active():
    db = FakeAsyncSession().add_rows(
        [{"id": "blk-1", "reason": "fraud_2024", "expires_at": None}]
    )
    ctx = make_rule_context(db=db)
    result = await NikBlacklistEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.passed is False
    assert result.reason_id == "NIK_BLACKLISTED"
    assert result.details["source"] == "internal_db"


@pytest.mark.asyncio
async def test_r01_passes_when_blacklist_expired():
    from datetime import datetime, timedelta, timezone

    yesterday = datetime.now(tz=timezone.utc) - timedelta(days=1)
    db = FakeAsyncSession().add_rows(
        [{"id": "blk-2", "reason": "old_case", "expires_at": yesterday}]
    )
    ctx = make_rule_context(db=db)
    result = await NikBlacklistEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.passed is True


@pytest.mark.asyncio
async def test_r01_fails_when_slik_kol5_present():
    db = FakeAsyncSession().add_rows([])
    snapshot = {
        "fasilitas": [
            {"kolektibilitas": 1, "nama_pelapor": "Bank A"},
            {"kolektibilitas": 5, "nama_pelapor": "Bank B"},
        ]
    }
    ctx = make_rule_context(db=db, slik_snapshot=snapshot)
    result = await NikBlacklistEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.passed is False
    assert result.reason_id == "NIK_BLACKLISTED"
    assert result.details["source"] == "slik_ojk_kol_5"
    assert result.details["bank"] == "Bank B"
