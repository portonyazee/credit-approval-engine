"""Integration test: AuditLogger -> live Postgres + immutability trigger.

Requires a running ``cae-postgres`` container with migrations applied.
The test creates its own Application row, appends a few audit events,
then attempts UPDATE/DELETE which the trigger must reject.

Marked ``integration`` so it can be deselected with ``-m "not integration"``.
"""
from __future__ import annotations

from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from cae.audit.logger import AuditLogger
from cae.audit.repository import AuditRepository
from cae.core.exceptions import AuditWriteException
from cae.persistence.db import (
    app_session_scope,
    dispose_engines,
    init_engines,
)
from cae.persistence.models import Application

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


# ---------------------------------------------------------------------------
# Fixtures
#
# asyncpg pools are bound to the event loop that created them. pytest-asyncio
# creates a fresh loop per test by default so we re-init engines per test
# and dispose at teardown - simple and reliable, with negligible runtime cost.
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def application_id():
    """Insert a throwaway Application row; clean it up at the end."""
    init_engines()
    nik_hash = "audit_int_" + ("z" * 54)
    app_id = uuid4()
    ref_id = f"CAE-INT-{app_id.hex[:8]}"

    async with app_session_scope() as s:
        async with s.begin():
            s.add(
                Application(
                    id=app_id,
                    reference_id=ref_id,
                    nik_hash=nik_hash,
                    nik_last4="0099",
                    payload={"smoke": True},
                    client_id="integration_test",
                    status="processing",
                )
            )

    try:
        yield app_id
    finally:
        # Cleanup: audit rows first via cae_admin role, then application row.
        async with app_session_scope() as s:
            async with s.begin():
                await s.execute(text("SET LOCAL ROLE cae_admin"))
                await s.execute(
                    text(
                        "DELETE FROM audit_events WHERE application_id = :app_id"
                    ),
                    {"app_id": app_id},
                )
        async with app_session_scope() as s:
            async with s.begin():
                await s.execute(
                    text("DELETE FROM applications WHERE id = :app_id"),
                    {"app_id": app_id},
                )
        await dispose_engines()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_audit_logger_appends_events_in_caller_session(application_id):
    """Three sequential events written within the same transaction land in DB."""
    async with app_session_scope() as s:
        async with s.begin():
            logger_obj = AuditLogger.from_session(s)
            await logger_obj.request_received(
                app_id=application_id,
                client_id="integration_test",
                request_id="req-001",
                payload_size_bytes=512,
                payload_hash="a" * 64,
            )
            await logger_obj.feature_built(
                app_id=application_id,
                completeness_pct=0.92,
                is_thinfile=False,
            )
            await logger_obj.decision_made(
                app_id=application_id,
                outcome="auto_approve_conditional",
                band="B",
                pd_score=0.07,
                credit_score=810,
                model_version="lgbm-int",
                threshold_version="2026.05.01",
                conditions={"min_dp_pct": 0.25},
                is_thinfile=False,
            )

    # Read back ordered by id (UUIDv7 not used here, BIGSERIAL).
    async with app_session_scope() as s:
        result = await s.execute(
            text(
                "SELECT id, event_type, event_data->>'outcome' AS outcome, actor "
                "FROM audit_events WHERE application_id = :a "
                "ORDER BY id"
            ),
            {"a": application_id},
        )
        rows = result.all()

    assert len(rows) == 3
    types = [r.event_type for r in rows]
    assert types == ["request_received", "feature_built", "decision_made"]
    assert rows[2].outcome == "auto_approve_conditional"
    assert all(r.actor == "system" for r in rows)


async def test_audit_immutability_trigger_blocks_update(application_id):
    """The DB-level trigger MUST refuse mutation on audit_events."""
    async with app_session_scope() as s:
        async with s.begin():
            logger_obj = AuditLogger.from_session(s)
            await logger_obj.error(
                app_id=application_id,
                component="integration_test",
                message="probe",
                details={"probe": True},
            )

    with pytest.raises((DBAPIError, Exception)) as exc:
        async with app_session_scope() as s:
            async with s.begin():
                await s.execute(
                    text(
                        "UPDATE audit_events SET event_type = 'rule_evaluated' "
                        "WHERE application_id = :a"
                    ),
                    {"a": application_id},
                )
    assert "append-only" in str(exc.value).lower()


async def test_audit_repository_rejects_invalid_event_type(application_id):
    """Schema validation kicks in before the SQL CHECK constraint."""
    async with app_session_scope() as s:
        async with s.begin():
            repo = AuditRepository(s)
            with pytest.raises(AuditWriteException) as exc:
                await repo.append(
                    application_id=application_id,
                    event_type="totally_made_up",
                    event_data={"foo": "bar"},
                )
            assert "schema validation" in exc.value.message.lower()


async def test_audit_repository_rejects_pii_in_payload(application_id):
    """The PII safety net catches a raw NIK before it reaches PostgreSQL."""
    async with app_session_scope() as s:
        async with s.begin():
            repo = AuditRepository(s)
            with pytest.raises(AuditWriteException) as exc:
                await repo.append(
                    application_id=application_id,
                    event_type="error",
                    event_data={
                        "component": "test",
                        "message": "applicant 3171012345670001 leaked",
                    },
                )
            assert exc.value.details.get("reason") == "pii_detected"
