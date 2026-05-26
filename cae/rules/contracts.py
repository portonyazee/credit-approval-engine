"""Rule evaluator contract types.

Spec reference: tech-spec.md section 3.4 (Evaluator Pattern).

Each rule implements the :class:`RuleEvaluator` protocol so the engine can
load them dynamically from ``definitions.yaml`` and execute them in order.

The contract is intentionally narrow:

* All evaluators are async (most need DB or Redis lookups).
* Inputs are immutable - evaluators MUST NOT mutate ``request`` or ``ctx``.
* Output is a structured :class:`RuleEvalResult` ready to be embedded in an
  ``audit_events`` row, so it carries no PII (only nik_hash is exposed via
  ``ctx.nik_hash``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from cae.schemas.credit import CreditApplyRequest


# ---------------------------------------------------------------------------
# Result envelope
# ---------------------------------------------------------------------------


class RuleEvalResult(BaseModel):
    """Outcome of a single rule evaluation, suitable for audit logs."""

    rule_id: str = Field(..., description="e.g. 'R04'")
    rule_name: str | None = None
    framework: str = Field(default="Hard Policy")
    severity: str = Field(default="hard_reject")
    passed: bool
    reason_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))
    eval_duration_ms: int | None = None
    skipped: bool = False

    def to_audit_dict(self) -> dict[str, Any]:
        """Compact dict for the ``audit_events.event_data.rule_evaluated`` payload."""
        return {
            "rule_id": self.rule_id,
            "passed": self.passed,
            "skipped": self.skipped,
            "reason_id": self.reason_id,
            "details": self.details,
            "eval_duration_ms": self.eval_duration_ms,
        }


# ---------------------------------------------------------------------------
# Execution context shared across all evaluators in a single request
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RuleContext:
    """Shared execution context for one credit application.

    The engine builds a ``RuleContext`` once per request and passes it to
    every evaluator. Mutable fields like ``slik_snapshot`` are populated by
    the pipeline before rules run when fresh SLIK data is available.
    """

    nik_hash: str
    nik_last4: str
    db: AsyncSession
    redis: Redis
    application_id: str | None = None
    slik_snapshot: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evaluator Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class RuleEvaluator(Protocol):
    """Async protocol implemented by each rule under ``rules/evaluators/``."""

    rule_id: str

    async def evaluate(
        self,
        request: CreditApplyRequest,
        ctx: RuleContext,
        params: dict[str, Any],
    ) -> RuleEvalResult: ...


# ---------------------------------------------------------------------------
# Engine-level aggregate
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RuleExecutionReport:
    """Aggregated output of running the rule engine for one request."""

    results: list[RuleEvalResult]
    config_version: str

    @property
    def hard_rejected(self) -> bool:
        return any(
            (not r.passed) and (not r.skipped) and r.severity == "hard_reject"
            for r in self.results
        )

    def first_hard_reject(self) -> RuleEvalResult | None:
        for r in self.results:
            if (not r.passed) and (not r.skipped) and r.severity == "hard_reject":
                return r
        return None

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "config_version": self.config_version,
            "results": [r.to_audit_dict() for r in self.results],
            "outcome": "hard_reject" if self.hard_rejected else "passed",
        }


__all__ = [
    "RuleContext",
    "RuleEvalResult",
    "RuleEvaluator",
    "RuleExecutionReport",
]
