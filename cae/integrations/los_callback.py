"""LOS callback client - **stub for MVP**.

Spec reference: tech-spec.md section 4.8 (Out of Scope).

The MVP relies on synchronous responses + LOS-side polling. Async
webhook callbacks to LOS are explicitly deferred to Phase 2/3, but we
expose the interface here so future code can swap in a concrete
implementation without touching pipeline call sites.
"""
from __future__ import annotations

from typing import Any, Protocol

from cae.core.logging import get_logger

logger = get_logger(__name__)


class LosCallback(Protocol):
    """Protocol for any future LOS callback dispatcher."""

    async def emit_decision(self, application_id: str, payload: dict[str, Any]) -> None: ...


class NullLosCallback:
    """No-op implementation. Used until Phase 2 webhook infra lands."""

    async def emit_decision(self, application_id: str, payload: dict[str, Any]) -> None:
        logger.debug(
            "los_callback_skipped_mvp",
            application_id=application_id,
            outcome=payload.get("outcome"),
        )


__all__ = ["LosCallback", "NullLosCallback"]
