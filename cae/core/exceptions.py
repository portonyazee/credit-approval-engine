"""Domain exception hierarchy for the Credit Approval Engine.

All custom exceptions inherit from :class:`CAEException` so the API layer can
map them to HTTP error codes (see ``api/deps.py``) and the audit logger can
record structured ``error`` events.

Spec reference: tech-spec.md sections 1.5 (Failure Modes) and 3.1 (Error Codes).
"""
from __future__ import annotations

from typing import Any


class CAEException(Exception):
    """Base class for all CAE domain errors.

    Attributes:
        code: Stable machine-readable identifier (e.g. ``UNAUTHORIZED``).
        message: Human-readable description.
        http_status: HTTP status code suggested for API responses.
        details: Optional structured payload included in error responses
            and audit log entries (must NOT contain PII).
    """

    code: str = "CAE_INTERNAL_ERROR"
    http_status: int = 500

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        code: str | None = None,
        http_status: int | None = None,
    ) -> None:
        self.message = message or self.__class__.__doc__ or self.__class__.__name__
        self.details: dict[str, Any] = details or {}
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


# ---------------------------------------------------------------------------
# 4xx - request / business validation errors
# ---------------------------------------------------------------------------


class InvalidPayloadException(CAEException):
    """Request body fails Pydantic schema validation."""

    code = "INVALID_PAYLOAD"
    http_status = 400


class InvalidNIKFormatException(CAEException):
    """NIK does not match the 16-digit national format."""

    code = "INVALID_NIK_FORMAT"
    http_status = 400


class UnauthorizedException(CAEException):
    """Missing/expired API key or invalid JWT signature."""

    code = "UNAUTHORIZED"
    http_status = 401


class ForbiddenException(CAEException):
    """Authenticated principal lacks the required scope."""

    code = "FORBIDDEN"
    http_status = 403


class DuplicateApplicationException(CAEException):
    """Replay collision detected via idempotency key or NIK dedup window."""

    code = "DUPLICATE_APPLICATION"
    http_status = 409


class BusinessValidationException(CAEException):
    """Payload structurally valid but violates a business invariant."""

    code = "BUSINESS_VALIDATION_FAILED"
    http_status = 422


class RateLimitExceededException(CAEException):
    """Client exceeded the per-minute API quota."""

    code = "RATE_LIMIT_EXCEEDED"
    http_status = 429

    def __init__(self, retry_after_seconds: int = 60, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.retry_after_seconds = retry_after_seconds
        self.details.setdefault("retry_after_seconds", retry_after_seconds)


# ---------------------------------------------------------------------------
# Rule engine signals (caught by pipeline, not surfaced as raw HTTP errors)
# ---------------------------------------------------------------------------


class RuleRejectException(CAEException):
    """Raised when a deterministic hard-policy rule (R01-R07) rejects the application.

    The pipeline converts this into a normal ``200 OK`` response with
    ``outcome=auto_reject_rule``; it is NOT an HTTP error per spec section 3.1.
    """

    code = "RULE_REJECTED"
    http_status = 200

    def __init__(
        self,
        rule_id: str,
        reason_id: str,
        *,
        rule_name: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=f"Rejected by rule {rule_id} ({reason_id})",
            details={
                "rule_id": rule_id,
                "reason_id": reason_id,
                "rule_name": rule_name,
                **(details or {}),
            },
        )
        self.rule_id = rule_id
        self.reason_id = reason_id


# ---------------------------------------------------------------------------
# 5xx - infrastructure / dependency failures
# ---------------------------------------------------------------------------


class ServiceDegradedException(CAEException):
    """Critical infrastructure dependency is down (model/audit DB)."""

    code = "SERVICE_DEGRADED"
    http_status = 503


class ModelLoadException(ServiceDegradedException):
    """LightGBM model artefact failed to load from the registry."""

    code = "MODEL_LOAD_FAILED"


class AuditWriteException(ServiceDegradedException):
    """Audit log write failed - per spec 1.5 we MUST fail closed."""

    code = "AUDIT_WRITE_FAILED"


class UpstreamSlikUnavailableException(CAEException):
    """SLIK OJK upstream timed out or returned a non-recoverable error.

    Pipeline catches this and downgrades to the thin-file fallback path.
    Only surfaced as ``HTTP 504 UPSTREAM_TIMEOUT`` if the caller explicitly
    requested a non-degraded scoring path.
    """

    code = "UPSTREAM_TIMEOUT"
    http_status = 504


class CircuitBreakerOpenException(UpstreamSlikUnavailableException):
    """SLIK circuit breaker is in the OPEN state, calls short-circuited."""

    code = "UPSTREAM_CIRCUIT_OPEN"


__all__ = [
    "AuditWriteException",
    "BusinessValidationException",
    "CAEException",
    "CircuitBreakerOpenException",
    "DuplicateApplicationException",
    "ForbiddenException",
    "InvalidNIKFormatException",
    "InvalidPayloadException",
    "ModelLoadException",
    "RateLimitExceededException",
    "RuleRejectException",
    "ServiceDegradedException",
    "UnauthorizedException",
    "UpstreamSlikUnavailableException",
]
