"""Unit tests for ``cae.audit`` (schema validation + PII guard + logger API)."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from cae.audit.repository import _scan_for_pii
from cae.audit.schemas import AUDIT_EVENT_TYPES, AuditEventData
from cae.core.exceptions import AuditWriteException
from cae.persistence.models import AuditEvent
from cae.audit.logger import AuditLogger


_VALIDATOR: TypeAdapter[AuditEventData] = TypeAdapter(AuditEventData)


# ---------------------------------------------------------------------------
# Schema discriminator
# ---------------------------------------------------------------------------


def test_schema_count_matches_db_check_constraint():
    """``audit_events.event_type`` SQL CHECK lists exactly these 9 values."""
    assert len(AUDIT_EVENT_TYPES) == 9
    assert set(AUDIT_EVENT_TYPES) == {
        "request_received",
        "validation_passed",
        "rule_evaluated",
        "feature_built",
        "model_scored",
        "decision_made",
        "error",
        "review_claimed",
        "review_decided",
    }


def test_request_received_payload_validates():
    payload = {
        "event_type": "request_received",
        "client_id": "los_retail_jakarta",
        "request_id": "abc-123",
        "payload_size_bytes": 4321,
        "payload_hash": "a" * 64,
    }
    parsed = _VALIDATOR.validate_python(payload)
    assert parsed.event_type == "request_received"
    assert parsed.payload_hash == "a" * 64


def test_decision_made_payload_validates():
    payload = {
        "event_type": "decision_made",
        "outcome": "auto_approve_conditional",
        "band": "B",
        "pd_score": 0.0624,
        "credit_score": 815,
        "model_version": "lgbm-v1.2.0",
        "threshold_version": "2026.05.01",
        "conditions": {"min_dp_pct": 0.25},
        "is_thinfile": False,
    }
    parsed = _VALIDATOR.validate_python(payload)
    assert parsed.outcome == "auto_approve_conditional"
    assert parsed.band == "B"


def test_invalid_event_type_rejected():
    with pytest.raises(ValidationError):
        _VALIDATOR.validate_python({"event_type": "totally_made_up", "foo": "bar"})


def test_invalid_band_rejected():
    with pytest.raises(ValidationError):
        _VALIDATOR.validate_python(
            {
                "event_type": "decision_made",
                "outcome": "auto_approve",
                "band": "Z",
            }
        )


def test_extra_keys_rejected():
    with pytest.raises(ValidationError):
        _VALIDATOR.validate_python(
            {
                "event_type": "feature_built",
                "completeness_pct": 0.95,
                "is_thinfile": False,
                "extra_field": "nope",
            }
        )


# ---------------------------------------------------------------------------
# PII guard
# ---------------------------------------------------------------------------


def test_pii_guard_rejects_nik_in_string_field():
    with pytest.raises(AuditWriteException) as exc:
        _scan_for_pii({"message": "applicant nik 3171012345670001 leaked"})
    assert exc.value.details["reason"] == "pii_detected"


def test_pii_guard_rejects_phone_in_string_field():
    with pytest.raises(AuditWriteException):
        _scan_for_pii({"contact": "kontak +6281234567890"})


def test_pii_guard_walks_nested_lists_and_dicts():
    payload = {
        "results": [
            {
                "rule_id": "R01",
                "details": {"note": "found 3171012345670001 in payload"},
            }
        ]
    }
    with pytest.raises(AuditWriteException):
        _scan_for_pii(payload)


def test_pii_guard_passes_clean_payloads():
    _scan_for_pii(
        {
            "model_version": "lgbm-v1",
            "shap_top_positive": ["dti_ratio", "ltv_ratio"],
            "details": {"n": 3, "ok": True},
        }
    )


# ---------------------------------------------------------------------------
# AuditLogger convenience helpers (with a fake writer to verify wiring)
# ---------------------------------------------------------------------------


class _FakeWriter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def append(
        self,
        *,
        application_id,
        event_type,
        event_data,
        actor="system",
    ) -> AuditEvent:
        self.calls.append(
            {
                "application_id": application_id,
                "event_type": event_type,
                "event_data": event_data,
                "actor": actor,
            }
        )
        return AuditEvent(
            application_id=application_id,
            event_type=event_type,
            event_data=event_data,
            actor=actor,
        )


@pytest.mark.asyncio
async def test_logger_emit_routes_through_writer():
    writer = _FakeWriter()
    logger_obj = AuditLogger(writer)
    app_id = uuid4()

    await logger_obj.emit(
        app_id=app_id,
        event_type="feature_built",
        data={"completeness_pct": 0.9, "is_thinfile": False},
    )
    assert len(writer.calls) == 1
    assert writer.calls[0]["event_type"] == "feature_built"
    assert writer.calls[0]["actor"] == "system"


@pytest.mark.asyncio
async def test_logger_review_helpers_record_analyst_actor():
    writer = _FakeWriter()
    logger_obj = AuditLogger(writer)
    app_id = uuid4()

    await logger_obj.review_claimed(app_id=app_id, analyst_id="analyst_42")
    await logger_obj.review_decided(
        app_id=app_id,
        analyst_id="analyst_42",
        action="approved",
        notes_length=120,
    )
    assert writer.calls[0]["actor"] == "analyst_42"
    assert writer.calls[0]["event_type"] == "review_claimed"
    assert writer.calls[1]["actor"] == "analyst_42"
    assert writer.calls[1]["event_type"] == "review_decided"
    assert writer.calls[1]["event_data"]["action"] == "approved"


@pytest.mark.asyncio
async def test_logger_decision_made_packs_all_fields():
    writer = _FakeWriter()
    logger_obj = AuditLogger(writer)
    app_id = uuid4()

    await logger_obj.decision_made(
        app_id=app_id,
        outcome="auto_approve_conditional",
        band="B",
        pd_score=0.07,
        credit_score=810,
        model_version="lgbm-v1",
        threshold_version="2026.05.01",
        conditions={"min_dp_pct": 0.25, "approved_amount": 157500000.0},
        is_thinfile=False,
    )
    payload = writer.calls[0]["event_data"]
    assert payload["outcome"] == "auto_approve_conditional"
    assert payload["band"] == "B"
    assert payload["conditions"]["min_dp_pct"] == 0.25
