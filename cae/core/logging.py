"""Structured JSON logging with strict PII redaction.

Spec reference: tech-spec.md section 4.3.1 (Structured Logging Architecture).

Key behaviours:
* All logs are emitted as one-line JSON to stdout via :mod:`structlog`.
* A ``request_id`` (UUIDv7) and optional ``application_id`` are bound into
  the context for the lifetime of an HTTP request.
* PII fields (NIK plaintext, full name, address, phone, email) are detected
  and replaced with the literal string ``[REDACTED]`` before serialisation.
* In ``development`` the renderer falls back to the human-friendly console
  renderer, in ``staging``/``production`` strict JSON is enforced.
"""
from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping, MutableMapping
from typing import Any

import structlog
from structlog.types import EventDict, Processor

from cae.core.config import Settings, get_settings

# ---------------------------------------------------------------------------
# PII redaction
# ---------------------------------------------------------------------------

REDACTED_PLACEHOLDER = "[REDACTED]"

# Field names treated as PII regardless of value type.
_PII_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "nik",
        "nik_plain",
        "nama",
        "nama_lengkap",
        "no_telepon",
        "phone",
        "email",
        "alamat",
        "address",
        "jalan",
        "tanggal_lahir",
        "applicant",
    }
)

# Patterns that match PII inside free-text values.
_NIK_REGEX = re.compile(r"\b\d{16}\b")
_PHONE_REGEX = re.compile(r"\+?62\d{9,12}|\b08\d{8,11}\b")
_EMAIL_REGEX = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def _redact_string(value: str) -> str:
    redacted = _NIK_REGEX.sub(REDACTED_PLACEHOLDER, value)
    redacted = _PHONE_REGEX.sub(REDACTED_PLACEHOLDER, redacted)
    redacted = _EMAIL_REGEX.sub(REDACTED_PLACEHOLDER, redacted)
    return redacted


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, Mapping):
        return {k: _redact_pair(k, v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_redact_value(v) for v in value)
    return value


def _redact_pair(key: Any, value: Any) -> Any:
    if isinstance(key, str) and key.lower() in _PII_FIELD_NAMES:
        return REDACTED_PLACEHOLDER
    return _redact_value(value)


def redact_pii_processor(
    _logger: Any, _method_name: str, event_dict: EventDict
) -> EventDict:
    """Structlog processor that strips PII from log records.

    The processor walks the entire ``event_dict`` and replaces values keyed
    by known-PII names, plus values whose string content matches a NIK,
    phone, or email pattern.
    """
    sanitised: dict[str, Any] = {}
    for key, value in event_dict.items():
        sanitised[key] = _redact_pair(key, value)
    return sanitised


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _build_processors(settings: Settings) -> list[Processor]:
    pre_chain: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        redact_pii_processor,
    ]

    if settings.app_env == "development":
        pre_chain.append(structlog.dev.ConsoleRenderer(colors=True))
    else:
        pre_chain.append(structlog.processors.JSONRenderer(sort_keys=False))

    return pre_chain


def configure_logging(settings: Settings | None = None) -> None:
    """Configure stdlib logging + structlog. Idempotent (safe to call twice)."""
    settings = settings or get_settings()

    # Reset handlers so re-invocation in tests stays deterministic.
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(settings.log_level.upper())

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(settings.log_level.upper())
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)

    # Quiet a few noisy libraries by default.
    for noisy in ("uvicorn.access", "asyncio", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    structlog.configure(
        processors=_build_processors(settings),
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(settings.log_level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound logger. Configure first via :func:`configure_logging`."""
    return structlog.get_logger(name) if name else structlog.get_logger()


def bind_request_context(
    *, request_id: str, **kwargs: Any
) -> MutableMapping[str, Any]:
    """Bind request-scoped fields into the structlog contextvars.

    Returns the context dict so callers can clear it via
    :func:`structlog.contextvars.clear_contextvars` at request end.
    """
    structlog.contextvars.bind_contextvars(request_id=request_id, **kwargs)
    return structlog.contextvars._CONTEXT.get()  # type: ignore[attr-defined]


__all__ = [
    "REDACTED_PLACEHOLDER",
    "bind_request_context",
    "configure_logging",
    "get_logger",
    "redact_pii_processor",
]
