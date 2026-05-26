"""Unit tests for R02 DuplicateApplicationEvaluator."""
from __future__ import annotations

import pytest

from cae.rules.evaluators.duplicate_application import DuplicateApplicationEvaluator
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import FakeAsyncSession, FakeRedis, make_rule_context


@pytest.mark.asyncio
async def test_r02_passes_when_redis_empty_and_db_empty():
    db = FakeAsyncSession().add_rows([])
    ctx = make_rule_context(db=db, redis=FakeRedis())
    result = await DuplicateApplicationEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.rule_id == "R02"
    assert result.passed is True


@pytest.mark.asyncio
async def test_r02_fails_when_redis_hit_with_different_application_id():
    redis = FakeRedis({"dedup:" + ("a" * 64): "previous-app-id-123"})
    ctx = make_rule_context(redis=redis, application_id="current-app-456")
    result = await DuplicateApplicationEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={"lookback_days": 30}
    )
    assert result.passed is False
    assert result.reason_id == "DUPLICATE_APPLICATION"
    assert result.details["source"] == "redis_cache"
    assert result.details["original_application_id"] == "previous-app-id-123"


@pytest.mark.asyncio
async def test_r02_passes_when_redis_hit_matches_self_application_id():
    """Replay safety: same X-Request-ID retried should not be flagged duplicate."""
    redis = FakeRedis({"dedup:" + ("a" * 64): "current-app-456"})
    ctx = make_rule_context(redis=redis, application_id="current-app-456")
    result = await DuplicateApplicationEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={}
    )
    assert result.passed is True
    assert result.details["source"] == "redis_cache_self_match"


@pytest.mark.asyncio
async def test_r02_fails_when_db_hit_within_lookback_window():
    db = FakeAsyncSession().add_rows([{"id": "old-app-789"}])
    redis = FakeRedis()
    ctx = make_rule_context(db=db, redis=redis, application_id="new-app-111")
    result = await DuplicateApplicationEvaluator().evaluate(
        make_credit_apply_request(), ctx, params={"lookback_days": 30}
    )
    assert result.passed is False
    assert result.details["source"] == "postgres_db"
    assert result.details["original_application_id"] == "old-app-789"
    # Verify redis was primed for next call
    cached = await redis.get("dedup:" + ("a" * 64))
    assert cached == b"old-app-789"
