"""Security primitives: NIK hashing, API key verification, JWT issue/verify.

Spec reference:
* tech-spec.md section 2.2 (nik_hash via SHA-256 + pepper)
* tech-spec.md section 4.1 (API key bcrypt + JWT HS256 + JWT denylist)
* tech-spec.md section 4.4 (PII handling)
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import bcrypt
from jose import JWTError, jwt
from jose.exceptions import ExpiredSignatureError

from cae.core.config import Settings, get_settings
from cae.core.exceptions import (
    InvalidNIKFormatException,
    UnauthorizedException,
)

JWT_ALGORITHM = "HS256"
NIK_LENGTH = 16


# ---------------------------------------------------------------------------
# NIK hashing (SHA-256 with secret pepper)
# ---------------------------------------------------------------------------


def validate_nik_format(nik: str) -> str:
    """Strict 16-digit numeric NIK validation. Returns the trimmed value."""
    cleaned = nik.strip()
    if len(cleaned) != NIK_LENGTH or not cleaned.isdigit():
        raise InvalidNIKFormatException(
            details={"expected_length": NIK_LENGTH, "got_length": len(cleaned)}
        )
    return cleaned


def hash_nik(nik: str, settings: Settings | None = None) -> str:
    """Return the lowercase hex SHA-256 of ``nik || pepper``.

    The pepper is held in env var ``CAE_NIK_HASH_PEPPER``; rotation is a
    documented runbook (``docs/runbooks/secret-rotation.md``).
    """
    settings = settings or get_settings()
    cleaned = validate_nik_format(nik)
    pepper = settings.nik_hash_pepper.get_secret_value().encode("utf-8")
    digest = hashlib.sha256(cleaned.encode("utf-8") + pepper).hexdigest()
    return digest


def nik_last4(nik: str) -> str:
    """Last 4 digits for UI display (spec 2.2 ``nik_last4``)."""
    cleaned = validate_nik_format(nik)
    return cleaned[-4:]


# ---------------------------------------------------------------------------
# API key hashing (bcrypt cost 12)
# ---------------------------------------------------------------------------

API_KEY_PREFIX = "cae_"
API_KEY_BCRYPT_ROUNDS = 12


def generate_api_key() -> str:
    """Issue a fresh ``cae_<32-char-base32>`` API key (spec section 4.1)."""
    raw = secrets.token_urlsafe(32)
    return f"{API_KEY_PREFIX}{raw}"


def hash_api_key(api_key: str) -> str:
    """Return the bcrypt hash for storage in ``api_keys.key_hash``."""
    salt = bcrypt.gensalt(rounds=API_KEY_BCRYPT_ROUNDS)
    return bcrypt.hashpw(api_key.encode("utf-8"), salt).decode("utf-8")


def verify_api_key(api_key: str, key_hash: str) -> bool:
    """Constant-time verification of an API key against a stored bcrypt hash."""
    if not api_key or not key_hash:
        return False
    try:
        return bcrypt.checkpw(api_key.encode("utf-8"), key_hash.encode("utf-8"))
    except ValueError:
        # Malformed hash - treat as auth failure rather than crashing.
        return False


# ---------------------------------------------------------------------------
# JWT (HS256, short-lived sessions for cae-review-ui)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TokenPayload:
    """Decoded JWT claims used by the API auth dependency."""

    subject: str
    scopes: tuple[str, ...]
    issued_at: datetime
    expires_at: datetime
    jti: str
    raw: dict[str, Any]

    @property
    def is_expired(self) -> bool:
        return datetime.now(tz=timezone.utc) >= self.expires_at

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes


def create_access_token(
    subject: str,
    *,
    scopes: list[str] | tuple[str, ...] | None = None,
    settings: Settings | None = None,
    expires_in: int | None = None,
) -> tuple[str, TokenPayload]:
    """Issue a signed JWT and return ``(token_str, decoded_payload)``."""
    settings = settings or get_settings()
    now = datetime.now(tz=timezone.utc)
    exp = now + timedelta(seconds=expires_in or settings.jwt_expiry_seconds)
    jti = uuid4().hex
    claims: dict[str, Any] = {
        "sub": subject,
        "scopes": list(scopes or ()),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": jti,
    }
    token = jwt.encode(
        claims,
        settings.jwt_signing_key.get_secret_value(),
        algorithm=JWT_ALGORITHM,
    )
    payload = TokenPayload(
        subject=subject,
        scopes=tuple(claims["scopes"]),
        issued_at=now,
        expires_at=exp,
        jti=jti,
        raw=claims,
    )
    return token, payload


def decode_access_token(
    token: str,
    *,
    settings: Settings | None = None,
) -> TokenPayload:
    """Validate and decode a JWT.

    Tries the active signing key first, falling back to ``jwt_signing_key_old``
    during the 7-day rotation overlap window (spec 4.1 + 4.5).
    Raises :class:`UnauthorizedException` for any failure.
    """
    settings = settings or get_settings()
    keys: list[str] = [settings.jwt_signing_key.get_secret_value()]
    if settings.jwt_signing_key_old is not None:
        keys.append(settings.jwt_signing_key_old.get_secret_value())

    last_error: Exception | None = None
    for key in keys:
        try:
            claims = jwt.decode(token, key, algorithms=[JWT_ALGORITHM])
            return _claims_to_payload(claims)
        except ExpiredSignatureError as exc:
            raise UnauthorizedException(
                "Token expired", details={"reason": "expired"}
            ) from exc
        except JWTError as exc:
            last_error = exc
            continue

    raise UnauthorizedException(
        "Invalid token signature",
        details={"reason": "signature"},
    ) from last_error


def _claims_to_payload(claims: dict[str, Any]) -> TokenPayload:
    try:
        sub = str(claims["sub"])
        iat = datetime.fromtimestamp(int(claims["iat"]), tz=timezone.utc)
        exp = datetime.fromtimestamp(int(claims["exp"]), tz=timezone.utc)
        jti = str(claims["jti"])
    except (KeyError, ValueError, TypeError) as exc:
        raise UnauthorizedException(
            "Malformed JWT claims", details={"reason": "malformed"}
        ) from exc

    scopes_raw = claims.get("scopes", []) or []
    if isinstance(scopes_raw, str):
        scopes_raw = [scopes_raw]
    return TokenPayload(
        subject=sub,
        scopes=tuple(str(s) for s in scopes_raw),
        issued_at=iat,
        expires_at=exp,
        jti=jti,
        raw=claims,
    )


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------


def constant_time_equals(a: str, b: str) -> bool:
    """Wrapper around :func:`hmac.compare_digest` for plain strings."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


__all__ = [
    "API_KEY_PREFIX",
    "JWT_ALGORITHM",
    "NIK_LENGTH",
    "TokenPayload",
    "constant_time_equals",
    "create_access_token",
    "decode_access_token",
    "generate_api_key",
    "hash_api_key",
    "hash_nik",
    "nik_last4",
    "validate_nik_format",
    "verify_api_key",
]
