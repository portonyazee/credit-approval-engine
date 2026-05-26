"""End-to-end engine tests: short-circuit + report aggregation.

These exercise :class:`cae.rules.engine.RuleEngine` against the real YAML
config, but every evaluator's DB/Redis dependency is replaced via the fakes
in ``tests/fixtures/rule_context.py``.
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from cae.rules.engine import RuleEngine
from tests.fixtures.credit import make_credit_apply_request
from tests.fixtures.rule_context import FakeAsyncSession, FakeRedis, make_rule_context


@pytest.fixture
def engine() -> RuleEngine:
    return RuleEngine.from_yaml()


@pytest.mark.asyncio
async def test_engine_passes_clean_baseline(engine: RuleEngine):
    """Baseline payload + empty DB/Redis = all 7 rules pass, no short-circuit."""
    db = FakeAsyncSession()
    # 1. R01 nik_blacklist - empty
    db.add_rows([])
    # 2. R06 fraud_watchlist - empty
    db.add_rows([])
    # R02 fallback DB lookup also empty (R02 only hits DB if redis miss).
    db.add_rows([])

    ctx = make_rule_context(db=db, redis=FakeRedis())
    report = await engine.execute(make_credit_apply_request(), ctx)

    assert report.config_version == "2026.05.01"
    assert len(report.results) == 7
    assert all(r.passed for r in report.results)
    assert not report.hard_rejected
    assert report.first_hard_reject() is None


@pytest.mark.asyncio
async def test_engine_short_circuits_on_first_hard_reject(engine: RuleEngine):
    """R01 fails -> R02..R07 reported as skipped, none executed."""
    db = FakeAsyncSession()
    db.add_rows([{"id": "blk-1", "reason": "test", "expires_at": None}])
    # R06 query is never reached, but enqueue empty just in case.
    db.add_rows([])

    ctx = make_rule_context(db=db, redis=FakeRedis())
    report = await engine.execute(make_credit_apply_request(), ctx)

    assert report.hard_rejected
    first = report.first_hard_reject()
    assert first is not None
    assert first.rule_id == "R01"
    assert first.reason_id == "NIK_BLACKLISTED"

    skipped_ids = [r.rule_id for r in report.results if r.skipped]
    assert skipped_ids == ["R02", "R03", "R04", "R05", "R06", "R07"]


@pytest.mark.asyncio
async def test_engine_short_circuits_on_r07_violation(engine: RuleEngine):
    """Tenor exceeds cap -> earlier rules pass, R07 fails, none after R07 to skip."""
    db = FakeAsyncSession()
    db.add_rows([])  # R01 blacklist
    db.add_rows([])  # R06 fraud
    db.add_rows([])  # R02 fallback

    ctx = make_rule_context(db=db, redis=FakeRedis())
    req = make_credit_apply_request(
        kendaraan={"kondisi": "BEKAS"},
        kredit={"tenor_bulan": 84},  # > 60 cap for BEKAS
    )
    report = await engine.execute(req, ctx)

    assert report.hard_rejected
    first = report.first_hard_reject()
    assert first is not None
    assert first.rule_id == "R07"
    assert first.reason_id == "TENOR_EXCEEDED"
    # R01..R06 all evaluated and passed
    passed_ids = [r.rule_id for r in report.results if r.passed]
    assert passed_ids == ["R01", "R02", "R03", "R04", "R05", "R06"]


@pytest.mark.asyncio
async def test_engine_audit_payload_includes_skipped_marker(engine: RuleEngine):
    db = FakeAsyncSession().add_rows(
        [{"id": "blk-1", "reason": "fraud", "expires_at": None}]
    )
    ctx = make_rule_context(db=db, redis=FakeRedis())
    report = await engine.execute(make_credit_apply_request(), ctx)
    audit = report.to_audit_dict()
    assert audit["outcome"] == "hard_reject"
    assert audit["config_version"] == "2026.05.01"
    assert any(r["skipped"] for r in audit["results"])


@pytest.mark.asyncio
async def test_engine_treats_evaluator_exception_as_skipped(monkeypatch, engine: RuleEngine):
    """If an evaluator raises, audit log marks it skipped with EVALUATOR_ERROR."""
    from cae.rules.evaluators import nik_blacklist

    async def boom(self, request, ctx, params):  # noqa: ARG001
        raise RuntimeError("simulated outage")

    monkeypatch.setattr(
        nik_blacklist.NikBlacklistEvaluator, "evaluate", boom, raising=True
    )

    db = FakeAsyncSession()
    for _ in range(4):
        db.add_rows([])
    ctx = make_rule_context(db=db, redis=FakeRedis())
    report = await engine.execute(make_credit_apply_request(), ctx)

    r01 = next(r for r in report.results if r.rule_id == "R01")
    assert r01.skipped is True
    assert r01.passed is False
    assert r01.reason_id == "EVALUATOR_ERROR"
    # Engine continues despite the exception; remaining rules ran.
    others_evaluated = [r for r in report.results if r.rule_id != "R01"]
    assert all(not r.skipped for r in others_evaluated)
