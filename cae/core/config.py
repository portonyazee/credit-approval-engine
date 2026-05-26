"""Application settings loaded from environment variables.

Spec reference: tech-spec.md section 4.5 (Configuration Management).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EnvName = Literal["development", "staging", "production"]


class Settings(BaseSettings):
    """Centralised configuration for cae-api, cae-review-ui, and cae-trainer.

    All env vars are prefixed with ``CAE_`` and loaded from ``.env`` in dev.
    Secrets are wrapped in :class:`SecretStr` so they don't leak in logs.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CAE_",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Core application -------------------------------------------------
    app_env: EnvName = Field(default="development", description="Deployment environment label.")
    log_level: str = Field(default="INFO", description="Root logger level (DEBUG/INFO/WARNING/...)")

    # --- Relational databases --------------------------------------------
    db_app_dsn: SecretStr = Field(
        ...,
        description="Async SQLAlchemy DSN for cae_app (transactional store).",
    )
    db_features_dsn: SecretStr = Field(
        ...,
        description="Async SQLAlchemy DSN for cae_features (feature store).",
    )
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=5, ge=0, le=50)

    # --- Redis cache ------------------------------------------------------
    redis_url: SecretStr = Field(..., description="redis:// URL incl. db index.")
    redis_pool_size: int = Field(default=20, ge=1, le=200)

    # --- Security ---------------------------------------------------------
    jwt_signing_key: SecretStr = Field(..., description="HS256 signing key (>= 32 bytes).")
    jwt_signing_key_old: SecretStr | None = Field(
        default=None,
        description="Previous signing key kept for the 7-day rotation overlap window.",
    )
    jwt_expiry_seconds: int = Field(default=3600, ge=60, le=86400)
    nik_hash_pepper: SecretStr = Field(
        ...,
        description="Pepper salt mixed with NIK before SHA-256 hashing.",
    )

    # --- Model registry ---------------------------------------------------
    model_registry_path: Path = Field(
        default=Path("./models"),
        description="Filesystem root for LightGBM artefacts.",
    )
    model_active_symlink: str = Field(default="active")

    # --- Upstream integrations -------------------------------------------
    slik_base_url: AnyHttpUrl = Field(..., description="SLIK OJK API base URL.")
    slik_api_key: SecretStr = Field(...)
    slik_timeout_seconds: float = Field(default=3.0, ge=0.5, le=10.0)
    slik_circuit_breaker_threshold: int = Field(default=5, ge=1, le=50)

    # --- Rate limiting ----------------------------------------------------
    default_rate_limit_per_minute: int = Field(default=100, ge=1)

    # --- Derived helpers --------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def model_active_path(self) -> Path:
        """Filesystem path to the active model directory (symlink target)."""
        return self.model_registry_path / self.model_active_symlink


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide singleton :class:`Settings` instance."""
    return Settings()  # type: ignore[call-arg]


__all__ = ["Settings", "get_settings"]
