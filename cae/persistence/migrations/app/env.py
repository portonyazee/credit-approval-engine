"""Alembic environment for the ``cae_app`` database.

Async-native: reuses the application's :class:`Settings` and the
``asyncpg`` driver already pinned in ``pyproject.toml``. Migrations
run inside an async event loop via :func:`Connection.run_sync`.
"""
from __future__ import annotations

import asyncio
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy.ext.asyncio import async_engine_from_config

# ---------------------------------------------------------------------------
# Make the ``cae`` package importable when alembic CLI is invoked from
# the project root (``cae/persistence/migrations/app`` -> 4 levels up).
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cae.core.config import get_settings  # noqa: E402
from cae.persistence.db import AppBase  # noqa: E402
from cae.persistence import models  # noqa: F401, E402  - register models on metadata

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = AppBase.metadata


def _dsn() -> str:
    """Return the asyncpg DSN for the cae_app database."""
    return get_settings().db_app_dsn.get_secret_value()


def run_migrations_offline() -> None:
    """Emit SQL without connecting to the database."""
    context.configure(
        url=_dsn().replace("+asyncpg", ""),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
        include_schemas=False,
        transaction_per_migration=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    cfg_section = config.get_section(config.config_ini_section) or {}
    cfg_section["sqlalchemy.url"] = _dsn()

    connectable = async_engine_from_config(cfg_section, prefix="sqlalchemy.")

    async with connectable.connect() as connection:
        await connection.run_sync(_do_run_migrations)
    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
