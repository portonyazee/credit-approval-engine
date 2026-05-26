"""End-to-end pipeline integration test.

Exercises ``run_decision_pipeline`` against the live infrastructure:
* Real PostgreSQL (cae_app + cae_features) with migrations applied
* Real Redis container
* Real LightGBM stub artefact via ModelLoader
* Real RuleEngine YAML config
* Mocked SLIK upstream via httpx.MockTransport (so we control the
  applicant's risk profile deterministically)

Three scenarios are covered:
1. Healthy applicant -> decision row + audit sequence persisted.
2. Hard-reject scenario via R04 (DTI too high) -> ``auto_reject_rule``
   stops the pipeline before the model runs (no ``feature_built`` /
   ``model_scored`` events).
3. SLIK upstream down -> circuit breaker increments, thin-file path
   activates, ``error`` audit event recorded.
"""
from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import httpx
import pytest
import pytest_asyncio
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy import text

from cae.audit.logger import AuditLogger
from cae.core.config import get_settings
from cae.core.security import hash_nik, nik_last4
from cae.decision.policy import DecisionPolicy
from cae.features.store import FeatureStore
from cae.integrations.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
)
from cae.integrations.slik_client import SlikClient
from cae.persistence.db import (
    app_session_scope,
    dispose_engines,
    features_session_scope,
    init_engines,
)
from cae.pipeline.context import PipelineContext, compute_payload_hash, serialise_payload
from cae.pipeline.decision_pipeline import run_decision_pipeline
from cae.rules.engine import RuleEngine
from cae.scoring.model_loader import get_model_loader, reset_model_loader
from cae.scoring.predictor import LightGBMPredictor
from cae.scoring.thinfile import ThinFilePredictor

from tests.fixtures.credit import make_credit_apply_request

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def settings():
    return get_settings()


@pytest_asyncio.fixture
async def redis(settings):
    rds = AsyncRedis.from_url(
        settings.redis_url.get_secret_value(), decode_responses=False
    )
    # Clean any leftover keys from prior runs.
    keys = await rds.keys("slik:*")
    if keys:
        await rds.delete(*keys)
    keys = await rds.keys("circuit:*")
    if keys:
        await rds.delete(*keys)
    yield rds
    keys = await rds.keys("slik:*")
    if keys:
        await rds.delete(*keys)
    keys = await rds.keys("circuit:*")
    if keys:
        await rds.delete(*keys)
    await rds.aclose()


@pytest_asyncio.fixture
async def engines():
    init_engines()
    yield
    await dispose_engines()


@pytest_asyncio.fixture
async def model():
    reset_model_loader()
    loader = get_model_loader()
    yield loader.load_active()
    reset_model_loader()


def _slik_handler_ok(applicant_nik: str):
    payload = {
        "fasilitas": [
            {"kolektibilitas": 1, "nama_pelapor": "Bank A"},
            {"kolektibilitas": 1, "nama_pelapor": "Bank B"},
        ],
        "extracted_at": "2026-05-26T07:00:00Z",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return handler


def _slik_handler_503():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "down"})

    return handler


async def _build_context(
    *,
    request_payload,
    redis_client: AsyncRedis,
    engines_ready: None,
    model_loaded,
    slik_handler,
):
    """Build a PipelineContext **and** return the underlying sessions / mock so
    the test can close them deterministically. Sessions are NOT opened inside
    a transaction so the orchestrator's own ``async with session.begin()``
    blocks own the transaction lifecycle.
    """
    settings = get_settings()
    nik = request_payload.applicant.nik

    from cae.persistence.db import app_session_factory, features_session_factory

    app_session = app_session_factory()()
    features_session = features_session_factory()()

    audit = AuditLogger.from_session(app_session)
    feature_store = FeatureStore(features_session, redis_client)
    rule_engine = RuleEngine.from_yaml()
    policy = DecisionPolicy.from_yaml()
    predictor = LightGBMPredictor(model=model_loaded)
    thin_predictor = ThinFilePredictor()

    breaker = CircuitBreaker(
        redis_client,
        CircuitBreakerConfig(
            name="slik", failure_threshold=2, recovery_timeout_seconds=60
        ),
    )
    http_mock = httpx.AsyncClient(
        transport=httpx.MockTransport(slik_handler),
        base_url="http://slik.test",
        timeout=2.0,
    )
    slik_client = SlikClient(
        redis_client,
        http_client=http_mock,
        breaker=breaker,
        settings=settings,
    )

    payload_bytes = serialise_payload(request_payload.model_dump(mode="json"))
    ctx = PipelineContext(
        request_id="req-int-001",
        client_id="los_integration",
        nik_hash=hash_nik(nik),
        nik_last4=nik_last4(nik),
        payload_hash=compute_payload_hash(payload_bytes),
        payload_size_bytes=len(payload_bytes),
        db_session=app_session,
        audit=audit,
        rule_engine=rule_engine,
        feature_store=feature_store,
        slik_client=slik_client,
        predictor=predictor,
        thinfile_predictor=thin_predictor,
        policy=policy,
        redis=redis_client,
    )
    return ctx, app_session, features_session, http_mock


async def _cleanup(app_session, features_session, http_mock, application_id):
    # Close test-owned resources first so we don't leave connections in
    # provisional state if the test failed mid-way.
    try:
        await http_mock.aclose()
    except Exception:
        pass
    try:
        await features_session.close()
    except Exception:
        pass
    try:
        await app_session.close()
    except Exception:
        pass

    if application_id is None:
        return

    async with app_session_scope() as cleanup_s:
        async with cleanup_s.begin():
            await cleanup_s.execute(text("SET LOCAL ROLE cae_admin"))
            await cleanup_s.execute(
                text(
                    "DELETE FROM audit_events WHERE application_id = :a"
                ),
                {"a": application_id},
            )
    async with app_session_scope() as cleanup_s:
        async with cleanup_s.begin():
            await cleanup_s.execute(
                text("DELETE FROM review_queue WHERE application_id = :a"),
                {"a": application_id},
            )
            await cleanup_s.execute(
                text("DELETE FROM decisions WHERE application_id = :a"),
                {"a": application_id},
            )
            await cleanup_s.execute(
                text("DELETE FROM applications WHERE id = :a"),
                {"a": application_id},
            )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_happy_path_persists_decision_and_full_audit_sequence(
    redis, engines, model
):
    request = make_credit_apply_request()
    ctx, app_s, feat_s, http_mock = await _build_context(
        request_payload=request,
        redis_client=redis,
        engines_ready=engines,
        model_loaded=model,
        slik_handler=_slik_handler_ok(request.applicant.nik),
    )

    try:
        result = await run_decision_pipeline(request, ctx)

        # Sanity: outcome is one of the expected bands.
        assert result.decision.outcome in {
            "auto_approve",
            "auto_approve_conditional",
            "refer_review",
            "auto_reject_score",
        }
        assert result.decision.threshold_version == "2026.05.01"
        assert result.application_id == ctx.application_id
        assert result.reference_id.startswith("CAE-")

        # Decision row persisted.
        async with app_session_scope() as q:
            row = (
                await q.execute(
                    text(
                        "SELECT outcome, band, model_version FROM decisions "
                        "WHERE application_id = :a"
                    ),
                    {"a": result.application_id},
                )
            ).first()
        assert row is not None
        assert row.outcome == result.decision.outcome

        # Audit sequence (full happy path = 5 events).
        async with app_session_scope() as q:
            events = (
                await q.execute(
                    text(
                        "SELECT event_type FROM audit_events "
                        "WHERE application_id = :a ORDER BY id"
                    ),
                    {"a": result.application_id},
                )
            ).scalars().all()
        assert events == [
            "request_received",
            "rule_evaluated",
            "feature_built",
            "model_scored",
            "decision_made",
        ]
    finally:
        await _cleanup(app_s, feat_s, http_mock, ctx.application_id)


async def test_hard_reject_short_circuits_before_scoring(
    redis, engines, model
):
    """High DTI -> R04 fires -> only request_received + rule_evaluated + decision_made."""
    request = make_credit_apply_request(
        finansial={
            "penghasilan_bulanan": Decimal("5000000"),
            "penghasilan_pasangan": Decimal("0"),
            "cicilan_lain_bulanan": Decimal("3500000"),
        },
        kendaraan={"harga": Decimal("220000000")},
        kredit={"dp_amount": Decimal("20000000"), "tenor_bulan": 12},
    )
    ctx, app_s, feat_s, http_mock = await _build_context(
        request_payload=request,
        redis_client=redis,
        engines_ready=engines,
        model_loaded=model,
        slik_handler=_slik_handler_ok(request.applicant.nik),
    )

    try:
        result = await run_decision_pipeline(request, ctx)
        assert result.decision.outcome == "auto_reject_rule"
        assert result.decision.band is None
        assert result.decision.pd_score is None
        assert result.decision.decision_reason.rejected_by_rule == "R04"
        assert result.decision.decision_reason.reason_id == "DTI_TOO_HIGH"

        # Audit sequence excludes feature_built / model_scored.
        async with app_session_scope() as q:
            events = (
                await q.execute(
                    text(
                        "SELECT event_type FROM audit_events "
                        "WHERE application_id = :a ORDER BY id"
                    ),
                    {"a": result.application_id},
                )
            ).scalars().all()
        assert events == ["request_received", "rule_evaluated", "decision_made"]
    finally:
        await _cleanup(app_s, feat_s, http_mock, ctx.application_id)


async def test_slik_upstream_down_degrades_to_thin_file_path(
    redis, engines, model
):
    """503 from SLIK twice -> circuit opens, pipeline finishes via thin-file."""
    request = make_credit_apply_request()
    ctx, app_s, feat_s, http_mock = await _build_context(
        request_payload=request,
        redis_client=redis,
        engines_ready=engines,
        model_loaded=model,
        slik_handler=_slik_handler_503(),
    )

    try:
        # Pre-trip the breaker so the pipeline observes OPEN immediately.
        await ctx.slik_client.breaker.force_open()

        result = await run_decision_pipeline(request, ctx)

        # Decision still happens, model_version may be the thinfile heuristic.
        assert result.decision.outcome  # any outcome is fine
        assert result.decision.is_thinfile is True
        assert result.decision.model_version == "thinfile-heuristic-v1"

        # Audit must include an `error` event capturing the SLIK failure.
        async with app_session_scope() as q:
            events = (
                await q.execute(
                    text(
                        "SELECT event_type FROM audit_events "
                        "WHERE application_id = :a ORDER BY id"
                    ),
                    {"a": result.application_id},
                )
            ).scalars().all()

        assert "error" in events
        # Error was logged before feature_built / model_scored / decision_made.
        assert events.index("error") < events.index("feature_built")
    finally:
        await _cleanup(app_s, feat_s, http_mock, ctx.application_id)
