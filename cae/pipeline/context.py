"""Pipeline-level DTOs and dependency container.

Spec reference: tech-spec.md section 3.3 (Pipeline Orchestration).

The orchestrator's surface area is intentionally narrow: a single coroutine
plus a frozen dependency bag built once at FastAPI startup. Tests can then
assemble a context with fakes (e.g. ``FakeRedis``, fake SLIK client, in-memory
audit writer) without touching the production wiring.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from cae.audit.logger import AuditLogger
from cae.decision.policy import DecisionPolicy
from cae.features.builders import BuilderContext
from cae.features.store import FeatureStore
from cae.rules.engine import RuleEngine
from cae.scoring.predictor import LightGBMPredictor
from cae.scoring.thinfile import ThinFilePredictor


# ---------------------------------------------------------------------------
# Slim protocols (let tests substitute fakes)
# ---------------------------------------------------------------------------


class SlikLike(Protocol):
    async def fetch_realtime_with_cache(
        self, nik: str, nik_hash: str
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Per-request context built by the orchestrator
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PipelineContext:
    """Bag of dependencies threaded through the orchestrator.

    A single instance is constructed per HTTP request. Components that
    need a per-request lifecycle (session, audit logger) are created here;
    long-lived components (rule engine, predictor, slik client) are
    injected from FastAPI app state.
    """

    # Per-request
    request_id: str
    client_id: str
    nik_hash: str
    nik_last4: str
    payload_hash: str
    payload_size_bytes: int
    db_session: AsyncSession
    audit: AuditLogger

    # Shared singletons
    rule_engine: RuleEngine
    feature_store: FeatureStore
    slik_client: SlikLike
    predictor: LightGBMPredictor
    thinfile_predictor: ThinFilePredictor
    policy: DecisionPolicy
    redis: Any  # avoids redis.asyncio import at module top-level

    # Mutable runtime state
    application_id: UUID | None = None
    reference_id: str | None = None

    def builder_context(self) -> BuilderContext:
        return BuilderContext(store=self.feature_store, nik_hash=self.nik_hash)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def compute_payload_hash(payload: bytes | str) -> str:
    """SHA-256 of the raw request body, used for tamper-detection and idempotency."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def serialise_payload(payload: dict[str, Any]) -> bytes:
    """Deterministic JSON encoding so payload_hash is stable across replays."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default).encode(
        "utf-8"
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


__all__ = [
    "PipelineContext",
    "SlikLike",
    "compute_payload_hash",
    "serialise_payload",
    "utc_now",
]
