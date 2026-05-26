"""SQLAlchemy async engines and session factories.

Spec reference:
* tech-spec.md section 1.4 (DB connection pool: 10 base + 5 overflow per worker)
* tech-spec.md section 2.1 (cae_app + cae_features physical separation)
* tech-spec.md section 4.2 (separate audit pool to avoid contention)

Two distinct engines are exposed because the spec mandates logical isolation:
* ``app_engine`` -> ``cae_app`` (transactional store: applications, decisions, audit, ...)
* ``features_engine`` -> ``cae_features`` (feature store: SLIK snapshots, history, market value)

Use :func:`get_app_session` / :func:`get_features_session` as FastAPI deps.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from cae.core.config import Settings, get_settings
from cae.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Declarative bases
# ---------------------------------------------------------------------------

# Two separate metadata namespaces so Alembic can autogenerate independent
# migrations for each database.


class AppBase(DeclarativeBase):
    """Base class for tables in the ``cae_app`` database."""


class FeaturesBase(DeclarativeBase):
    """Base class for tables in the ``cae_features`` database."""


# ---------------------------------------------------------------------------
# Engine + session bookkeeping
# ---------------------------------------------------------------------------

_DEFAULT_POOL_KW: Final[dict[str, object]] = {
    "pool_pre_ping": True,
    "pool_recycle": 1800,  # 30 min - matches typical PG idle_in_transaction_session_timeout
}


class _EngineRegistry:
    """Module-level container so engines can be lazily created and reset in tests."""

    app_engine: AsyncEngine | None = None
    features_engine: AsyncEngine | None = None
    app_sessionmaker: async_sessionmaker[AsyncSession] | None = None
    features_sessionmaker: async_sessionmaker[AsyncSession] | None = None


_registry = _EngineRegistry()


def _build_engine(dsn: str, settings: Settings, *, echo: bool = False) -> AsyncEngine:
    return create_async_engine(
        dsn,
        echo=echo,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        **_DEFAULT_POOL_KW,
    )


def init_engines(settings: Settings | None = None, *, echo: bool = False) -> None:
    """Create both engines and session factories. Idempotent."""
    settings = settings or get_settings()

    if _registry.app_engine is None:
        _registry.app_engine = _build_engine(
            settings.db_app_dsn.get_secret_value(), settings, echo=echo
        )
        _registry.app_sessionmaker = async_sessionmaker(
            _registry.app_engine,
            expire_on_commit=False,
            autoflush=False,
        )
        logger.info("db_engine_initialised", scope="app", pool_size=settings.db_pool_size)

    if _registry.features_engine is None:
        _registry.features_engine = _build_engine(
            settings.db_features_dsn.get_secret_value(), settings, echo=echo
        )
        _registry.features_sessionmaker = async_sessionmaker(
            _registry.features_engine,
            expire_on_commit=False,
            autoflush=False,
        )
        logger.info("db_engine_initialised", scope="features", pool_size=settings.db_pool_size)


async def dispose_engines() -> None:
    """Close all pooled connections. Call on FastAPI shutdown."""
    for label, engine in (
        ("app", _registry.app_engine),
        ("features", _registry.features_engine),
    ):
        if engine is not None:
            await engine.dispose()
            logger.info("db_engine_disposed", scope=label)
    _registry.app_engine = None
    _registry.features_engine = None
    _registry.app_sessionmaker = None
    _registry.features_sessionmaker = None


# ---------------------------------------------------------------------------
# Public accessors
# ---------------------------------------------------------------------------


def get_app_engine() -> AsyncEngine:
    if _registry.app_engine is None:
        init_engines()
    assert _registry.app_engine is not None
    return _registry.app_engine


def get_features_engine() -> AsyncEngine:
    if _registry.features_engine is None:
        init_engines()
    assert _registry.features_engine is not None
    return _registry.features_engine


def app_session_factory() -> async_sessionmaker[AsyncSession]:
    if _registry.app_sessionmaker is None:
        init_engines()
    assert _registry.app_sessionmaker is not None
    return _registry.app_sessionmaker


def features_session_factory() -> async_sessionmaker[AsyncSession]:
    if _registry.features_sessionmaker is None:
        init_engines()
    assert _registry.features_sessionmaker is not None
    return _registry.features_sessionmaker


# ---------------------------------------------------------------------------
# FastAPI-style dependencies
# ---------------------------------------------------------------------------


@asynccontextmanager
async def app_session_scope() -> AsyncIterator[AsyncSession]:
    """Async context manager yielding a transactional ``cae_app`` session."""
    factory = app_session_factory()
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def features_session_scope() -> AsyncIterator[AsyncSession]:
    """Async context manager yielding a transactional ``cae_features`` session."""
    factory = features_session_factory()
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def get_app_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: ``Depends(get_app_session)``."""
    async with app_session_scope() as session:
        yield session


async def get_features_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: ``Depends(get_features_session)``."""
    async with features_session_scope() as session:
        yield session


__all__ = [
    "AppBase",
    "FeaturesBase",
    "app_session_factory",
    "app_session_scope",
    "dispose_engines",
    "features_session_factory",
    "features_session_scope",
    "get_app_engine",
    "get_app_session",
    "get_features_engine",
    "get_features_session",
    "init_engines",
]
