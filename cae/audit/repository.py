"""Repository layer: inline INSERTs into ``audit_events``.

Spec reference: tech-spec.md section 4.2 (Audit Trail).

Hard rules from the spec, encoded here:

* **Synchronous inline writes only.** No background queue, no broker. The
  caller's session is reused so the audit row is part of the same SQL
  transaction as the business write that triggered it. If the database
  rejects the write the whole pipeline must fail.
* **Pydantic validation is mandatory.** ``event_data`` is sent through the
  discriminated union before insert; bad shapes are an
  :class:`AuditWriteException` not a quiet truncation.
* **No PII in payloads.** The schema layer constrains shapes; this module
  rejects payloads that contain a 16-digit numeric NIK or a phone-shaped
  string in ``message``-style fields. Cheap belt-and-braces, not a
  substitute for proper logging redaction.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from pydantic import TypeAdapter, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from cae.audit.schemas import AuditEventData
from cae.core.exceptions import AuditWriteException
from cae.core.logging import get_logger
from cae.persistence.models import AuditEvent

logger = get_logger(__name__)

_AUDIT_PAYLOAD_VALIDATOR = TypeAdapter(AuditEventData)

# Cheap PII heuristics applied as a final safety net.
_NIK_LIKE = re.compile(r"\b\d{16}\b")
_PHONE_LIKE = re.compile(r"\b(?:\+?62|08)\d{7,12}\b")


class AuditRepository:
    """Persists immutable audit rows inside the caller's session."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def append(
        self,
        *,
        application_id: UUID,
        event_type: str,
        event_data: dict[str, Any],
        actor: str = "system",
    ) -> AuditEvent:
        """Validate the payload and insert one ``audit_events`` row.

        Raises:
            AuditWriteException: schema validation failed or database
                rejected the insert (e.g. immutability trigger fired).
        """
        merged = {**event_data, "event_type": event_type}
        validated = self._validate_payload(merged)
        _scan_for_pii(validated.model_dump(mode="python"))

        row = AuditEvent(
            application_id=application_id,
            event_type=event_type,
            event_data=validated.model_dump(mode="json", exclude={"event_type"}),
            actor=actor,
            created_at=datetime.now(tz=timezone.utc),
        )

        try:
            self._session.add(row)
            await self._session.flush()
        except SQLAlchemyError as exc:
            raise AuditWriteException(
                "Failed to persist audit event",
                details={
                    "application_id": str(application_id),
                    "event_type": event_type,
                    "error": exc.__class__.__name__,
                },
            ) from exc

        logger.info(
            "audit_event_appended",
            event_type=event_type,
            application_id=str(application_id),
            actor=actor,
        )
        return row

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_payload(self, merged: dict[str, Any]) -> Any:
        try:
            return _AUDIT_PAYLOAD_VALIDATOR.validate_python(merged)
        except ValidationError as exc:
            raise AuditWriteException(
                "Audit event payload failed schema validation",
                details={
                    "event_type": merged.get("event_type"),
                    "errors": exc.errors(),
                },
            ) from exc


def _scan_for_pii(payload: Any) -> None:
    """Reject obvious PII leaks before they reach the database."""

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            if _NIK_LIKE.search(node) or _PHONE_LIKE.search(node):
                raise AuditWriteException(
                    "Refusing to persist audit event containing PII-shaped value",
                    details={"reason": "pii_detected"},
                )
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                _walk(v)

    _walk(payload)


__all__ = ["AuditRepository"]
