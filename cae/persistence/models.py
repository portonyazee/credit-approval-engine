"""ORM models for ``cae_app`` and ``cae_features`` databases.

Spec reference:
* tech-spec.md section 2.2 (cae_app transactional schema)
* tech-spec.md section 2.3 (cae_features feature store schema)

UUID strategy
-------------
All primary keys use UUIDv7 generated in application code via the :mod:`uuid7`
library. UUIDv7 is time-ordered which keeps B-tree indexes cache-friendly and
makes audit trails sortable by insertion order without an additional column.

Partitioning deviation (deferred)
---------------------------------
The spec calls for monthly range partitions on ``applications.submitted_at``
and ``audit_events.created_at``. Declarative PG partitioning requires the
partition key to be part of every PK and breaks FK targeting in a way that
hurts the MVP iteration speed. For Phase 1 we ship flat tables with proper
indexes; the partitioning DDL is filed as a follow-up migration tracked in
``docs/runbooks/partitioning.md``. Audit immutability (the compliance-critical
piece) is enforced via trigger + REVOKE in a hand-written Alembic step.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from uuid_extensions import uuid7  # provided by the `uuid7` PyPI package

from cae.persistence.db import AppBase, FeaturesBase

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _uuid7() -> UUID:
    """Return a fresh UUIDv7 (time-ordered)."""
    return uuid7()


def _utcnow() -> datetime:
    """UTC timestamp helper for application-side defaults."""
    return datetime.utcnow()


# ===========================================================================
# cae_app schema
# ===========================================================================


class Application(AppBase):
    """Raw credit application record (PII-stripped). Spec 2.2 ``applications``."""

    __tablename__ = "applications"
    __table_args__ = (
        Index("ix_applications_nik_hash", "nik_hash"),
        Index("ix_applications_submitted_at", "submitted_at"),
        Index("ix_applications_client_id", "client_id"),
        CheckConstraint(
            "status IN ('processing','decided','error')",
            name="ck_applications_status",
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=_uuid7)
    reference_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    nik_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    nik_last4: Mapped[str] = mapped_column(String(4), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    client_id: Mapped[str] = mapped_column(Text, nullable=False)
    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, default="processing")

    # Relationships (loaded selectively, never eager by default)
    decision: Mapped["Decision | None"] = relationship(
        back_populates="application", uselist=False
    )
    review_queue_entry: Mapped["ReviewQueue | None"] = relationship(
        back_populates="application", uselist=False
    )


class Decision(AppBase):
    """Engine decision outcome. Spec 2.2 ``decisions``."""

    __tablename__ = "decisions"
    __table_args__ = (
        CheckConstraint(
            "outcome IN ("
            "'auto_approve','auto_approve_conditional','refer_review',"
            "'auto_reject_rule','auto_reject_score'"
            ")",
            name="ck_decisions_outcome",
        ),
        CheckConstraint(
            "band IS NULL OR band IN ('A','B','C','D')",
            name="ck_decisions_band",
        ),
        Index("ix_decisions_outcome", "outcome"),
        Index("ix_decisions_decided_at", "decided_at"),
    )

    application_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("applications.id", ondelete="RESTRICT"),
        primary_key=True,
    )
    outcome: Mapped[str] = mapped_column(Text, nullable=False)
    band: Mapped[str | None] = mapped_column(String(1), nullable=True)
    pd_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 4), nullable=True)
    credit_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    decision_reason: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    conditions: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    processing_time_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    application: Mapped[Application] = relationship(back_populates="decision")


class AuditEvent(AppBase):
    """Append-only audit log. Spec 2.2 ``audit_events``.

    Immutability is enforced at the database level via trigger + REVOKE in a
    hand-written migration (see ``cae/persistence/migrations/versions/``).
    """

    __tablename__ = "audit_events"
    __table_args__ = (
        Index("ix_audit_events_app_created", "application_id", "created_at"),
        Index("ix_audit_events_event_type", "event_type"),
        CheckConstraint(
            "event_type IN ("
            "'request_received','validation_passed','rule_evaluated',"
            "'feature_built','model_scored','decision_made','error',"
            "'review_claimed','review_decided'"
            ")",
            name="ck_audit_events_event_type",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    application_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("applications.id", ondelete="RESTRICT"),
        nullable=False,
    )
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    event_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    actor: Mapped[str] = mapped_column(Text, nullable=False, default="system")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class BlacklistNIK(AppBase):
    """Internal NIK denylist. Spec 2.2 ``blacklist_nik``."""

    __tablename__ = "blacklist_nik"
    __table_args__ = (
        UniqueConstraint("nik_hash", name="uq_blacklist_nik_hash"),
        Index("ix_blacklist_nik_expires_at", "expires_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=_uuid7)
    nik_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class FraudWatchlist(AppBase):
    """Fraud watchlist. Spec 2.2 ``fraud_watchlist``."""

    __tablename__ = "fraud_watchlist"
    __table_args__ = (
        Index("ix_fraud_watchlist_nik_hash", "nik_hash"),
        CheckConstraint(
            "risk_level IN ('HIGH','CRITICAL')",
            name="ck_fraud_watchlist_risk_level",
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=_uuid7)
    nik_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    fraud_type: Mapped[str] = mapped_column(Text, nullable=False)
    risk_level: Mapped[str] = mapped_column(Text, nullable=False)
    reported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ReviewQueue(AppBase):
    """Manual review queue. Spec 2.2 ``review_queue``."""

    __tablename__ = "review_queue"
    __table_args__ = (
        Index("ix_review_queue_status_priority", "status", "priority_score"),
        Index("ix_review_queue_assigned_to", "assigned_to"),
        Index("ix_review_queue_sla_deadline", "sla_deadline"),
        CheckConstraint(
            "status IN ('unassigned','claimed','resolved')",
            name="ck_review_queue_status",
        ),
    )

    application_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("applications.id", ondelete="RESTRICT"),
        primary_key=True,
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, default="unassigned")
    priority_score: Mapped[Decimal] = mapped_column(Numeric(3, 2), nullable=False)
    assigned_to: Mapped[str | None] = mapped_column(Text, nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    sla_deadline: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    application: Mapped[Application] = relationship(back_populates="review_queue_entry")


class AnalystDecision(AppBase):
    """Manual analyst conclusion. Spec 2.2 ``analyst_decisions``."""

    __tablename__ = "analyst_decisions"
    __table_args__ = (
        Index("ix_analyst_decisions_application_id", "application_id"),
        Index("ix_analyst_decisions_analyst_id", "analyst_id"),
        CheckConstraint(
            "action IN ('approved','rejected')",
            name="ck_analyst_decisions_action",
        ),
        CheckConstraint("char_length(notes) >= 50", name="ck_analyst_decisions_notes_len"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=_uuid7)
    application_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("applications.id", ondelete="RESTRICT"),
        nullable=False,
    )
    analyst_id: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class APIKey(AppBase):
    """LOS / system API credentials. Spec 2.2 ``api_keys``."""

    __tablename__ = "api_keys"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=_uuid7)
    client_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    key_hash: Mapped[str] = mapped_column(Text, nullable=False)
    scopes: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default="[]"
    )
    rate_limit_per_minute: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


# ===========================================================================
# cae_features schema
# ===========================================================================


class SLIKSnapshot(FeaturesBase):
    """Cached SLIK OJK pull. Spec 2.3 ``slik_snapshots``."""

    __tablename__ = "slik_snapshots"
    __table_args__ = (
        Index("ix_slik_snapshots_nik_extracted", "nik_hash", "extracted_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=_uuid7)
    nik_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_slik_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ApplicantHistory(FeaturesBase):
    """Aggregated applicant payment history. Spec 2.3 ``applicant_history``."""

    __tablename__ = "applicant_history"

    nik_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    total_active_contracts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    historical_bad_contracts_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    average_dpd_3m: Mapped[Decimal] = mapped_column(
        Numeric(5, 2), nullable=False, default=Decimal("0.00")
    )
    last_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class VehicleMarketValue(FeaturesBase):
    """Vehicle valuation reference. Spec 2.3 ``vehicle_market_value``."""

    __tablename__ = "vehicle_market_value"
    __table_args__ = (
        Index("ix_vehicle_market_brand_model_year", "brand", "model", "year"),
        UniqueConstraint(
            "vehicle_type", "brand", "model", "year",
            name="uq_vehicle_market_unique",
        ),
        CheckConstraint(
            "vehicle_type IN ('MOBIL','MOTOR')",
            name="ck_vehicle_market_type",
        ),
        CheckConstraint("year >= 1990 AND year <= 2100", name="ck_vehicle_market_year"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=_uuid7)
    vehicle_type: Mapped[str] = mapped_column(Text, nullable=False)
    brand: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    estimated_market_value: Mapped[Decimal] = mapped_column(Numeric(15, 2), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


__all__ = [
    "APIKey",
    "AnalystDecision",
    "Application",
    "ApplicantHistory",
    "AuditEvent",
    "BlacklistNIK",
    "Decision",
    "FraudWatchlist",
    "ReviewQueue",
    "SLIKSnapshot",
    "VehicleMarketValue",
]
