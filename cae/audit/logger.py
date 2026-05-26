"""High-level audit logger consumed by the pipeline.

Spec reference: tech-spec.md section 4.2.

The pipeline orchestrator only knows about :class:`AuditLogger`; the
repository / schema layers are private implementation details. This split
lets us test the orchestrator without an event-loop session and lets the
trainer reuse a different backend if needed (e.g. a fixture-based capture
during integration tests).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from cae.audit.repository import AuditRepository
from cae.core.logging import get_logger
from cae.persistence.models import AuditEvent

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Protocols (allow swap-in fakes during tests)
# ---------------------------------------------------------------------------


class AuditWriter(Protocol):
    """Protocol implemented by both the SQL repository and test fakes."""

    async def append(
        self,
        *,
        application_id: UUID,
        event_type: str,
        event_data: dict[str, Any],
        actor: str = "system",
    ) -> AuditEvent: ...


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------


class AuditLogger:
    """Thin wrapper that the pipeline orchestrator uses to record events."""

    def __init__(self, writer: AuditWriter) -> None:
        self._writer = writer

    @classmethod
    def from_session(cls, session: AsyncSession) -> "AuditLogger":
        return cls(AuditRepository(session))

    async def emit(
        self,
        *,
        app_id: UUID,
        event_type: str,
        data: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> AuditEvent:
        """Append one audit row inside the caller's transaction."""
        return await self._writer.append(
            application_id=app_id,
            event_type=event_type,
            event_data=data or {},
            actor=actor,
        )

    # ------------------------------------------------------------------
    # Convenience helpers per event type so callers don't pass dicts.
    # ------------------------------------------------------------------

    async def request_received(
        self,
        *,
        app_id: UUID,
        client_id: str,
        request_id: str,
        payload_size_bytes: int,
        payload_hash: str,
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="request_received",
            data={
                "client_id": client_id,
                "request_id": request_id,
                "payload_size_bytes": payload_size_bytes,
                "payload_hash": payload_hash,
            },
        )

    async def rule_evaluated(
        self,
        *,
        app_id: UUID,
        config_version: str,
        outcome: str,
        results: list[dict[str, Any]],
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="rule_evaluated",
            data={
                "config_version": config_version,
                "outcome": outcome,
                "results": results,
            },
        )

    async def feature_built(
        self,
        *,
        app_id: UUID,
        completeness_pct: float,
        is_thinfile: bool,
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="feature_built",
            data={
                "completeness_pct": completeness_pct,
                "is_thinfile": is_thinfile,
            },
        )

    async def model_scored(
        self,
        *,
        app_id: UUID,
        model_version: str,
        pd_score: float,
        credit_score: int,
        is_thinfile: bool,
        shap_top_positive: list[str],
        shap_top_negative: list[str],
        inference_duration_ms: int,
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="model_scored",
            data={
                "model_version": model_version,
                "pd_score": pd_score,
                "credit_score": credit_score,
                "is_thinfile": is_thinfile,
                "shap_top_positive": shap_top_positive,
                "shap_top_negative": shap_top_negative,
                "inference_duration_ms": inference_duration_ms,
            },
        )

    async def decision_made(
        self,
        *,
        app_id: UUID,
        outcome: str,
        band: str | None,
        pd_score: float | None,
        credit_score: int | None,
        model_version: str | None,
        threshold_version: str | None,
        conditions: dict[str, Any] | None = None,
        is_thinfile: bool = False,
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="decision_made",
            data={
                "outcome": outcome,
                "band": band,
                "pd_score": pd_score,
                "credit_score": credit_score,
                "model_version": model_version,
                "threshold_version": threshold_version,
                "conditions": conditions or {},
                "is_thinfile": is_thinfile,
            },
        )

    async def error(
        self,
        *,
        app_id: UUID,
        component: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="error",
            data={
                "component": component,
                "message": message,
                "details": details or {},
            },
        )

    async def review_claimed(
        self,
        *,
        app_id: UUID,
        analyst_id: str,
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="review_claimed",
            data={"analyst_id": analyst_id},
            actor=analyst_id,
        )

    async def review_decided(
        self,
        *,
        app_id: UUID,
        analyst_id: str,
        action: str,
        notes_length: int,
    ) -> AuditEvent:
        return await self.emit(
            app_id=app_id,
            event_type="review_decided",
            data={
                "analyst_id": analyst_id,
                "action": action,
                "notes_length": notes_length,
            },
            actor=analyst_id,
        )


__all__ = ["AuditLogger", "AuditWriter"]
