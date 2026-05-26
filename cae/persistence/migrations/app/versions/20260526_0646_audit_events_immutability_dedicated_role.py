"""audit events immutability + dedicated role

Spec: tech-spec.md section 2.2 ``audit_events`` Immutability Enforcement.

What this migration does:
1. Creates a low-privilege role ``cae_app_user`` (the role the runtime
   service connects as) and an admin role ``cae_admin`` (only used for
   data lifecycle work, e.g. expired-data purge after 7 years).
2. Grants ``INSERT, SELECT`` on ``audit_events`` to ``cae_app_user`` and
   explicitly denies ``UPDATE, DELETE, TRUNCATE``.
3. Installs a ``BEFORE UPDATE OR DELETE`` trigger that raises an exception
   so even a privilege-escalated session cannot mutate audit history.

The MVP application connects as ``cae`` (superuser of the cluster) so the
trigger is the real enforcement mechanism today; the GRANT/REVOKE part
becomes effective once the deployment switches to least-privileged role
binding (tracked in docs/runbooks/deployment.md).

Revision ID: 435ec273be5b
Revises: 8957a8fa0e9a
Create Date: 2026-05-26 06:46:59.754121+00:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "435ec273be5b"
down_revision: Union[str, None] = "8957a8fa0e9a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


# ---------------------------------------------------------------------------
# Helpers
#
# IMPORTANT: asyncpg refuses to execute multiple semicolon-separated commands
# in a single prepared statement. Each DDL is therefore issued as its own
# ``op.execute()`` call. Multi-line statements (CREATE FUNCTION, DO blocks)
# remain a single statement and work fine.
# ---------------------------------------------------------------------------

CREATE_ROLES_SQL = """
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cae_app_user') THEN
        CREATE ROLE cae_app_user NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cae_admin') THEN
        CREATE ROLE cae_admin NOLOGIN;
    END IF;
    -- Grant the maintenance + app roles to whichever role currently runs the
    -- migration (typically the cluster owner). This makes ``SET LOCAL ROLE``
    -- work for the dev/test session that connects as the cluster owner. In
    -- production each runtime user must hold these roles via the deployment
    -- bootstrap (see docs/runbooks/deployment.md).
    EXECUTE format('GRANT cae_app_user, cae_admin TO %I', current_user);
END
$$;
"""

GRANT_AUDIT_STATEMENTS = (
    "GRANT USAGE ON SCHEMA public TO cae_app_user, cae_admin",
    "GRANT SELECT, INSERT ON audit_events TO cae_app_user",
    "REVOKE UPDATE, DELETE, TRUNCATE ON audit_events FROM cae_app_user",
    "GRANT SELECT, INSERT, UPDATE, DELETE ON audit_events TO cae_admin",
    "GRANT USAGE, SELECT ON SEQUENCE audit_events_id_seq TO cae_app_user, cae_admin",
)

CREATE_TRIGGER_FUNC_SQL = """
CREATE OR REPLACE FUNCTION cae_audit_events_no_mutation() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF current_user = 'cae_admin' THEN
        -- Admin role is allowed for legal retention purges only.
        RETURN COALESCE(NEW, OLD);
    END IF;
    RAISE EXCEPTION
        'Table audit_events is strictly append-only (op=%, role=%)',
        TG_OP, current_user
        USING ERRCODE = 'restrict_violation';
END;
$$;
"""

CREATE_TRIGGER_STATEMENTS = (
    "DROP TRIGGER IF EXISTS trg_audit_events_no_update ON audit_events",
    """
    CREATE TRIGGER trg_audit_events_no_update
        BEFORE UPDATE ON audit_events
        FOR EACH ROW EXECUTE FUNCTION cae_audit_events_no_mutation()
    """,
    "DROP TRIGGER IF EXISTS trg_audit_events_no_delete ON audit_events",
    """
    CREATE TRIGGER trg_audit_events_no_delete
        BEFORE DELETE ON audit_events
        FOR EACH ROW EXECUTE FUNCTION cae_audit_events_no_mutation()
    """,
)

DROP_TRIGGER_STATEMENTS = (
    "DROP TRIGGER IF EXISTS trg_audit_events_no_update ON audit_events",
    "DROP TRIGGER IF EXISTS trg_audit_events_no_delete ON audit_events",
    "DROP FUNCTION IF EXISTS cae_audit_events_no_mutation()",
)

REVOKE_AUDIT_STATEMENTS = (
    "REVOKE ALL ON audit_events FROM cae_app_user",
    "REVOKE ALL ON audit_events FROM cae_admin",
    "REVOKE ALL ON SEQUENCE audit_events_id_seq FROM cae_app_user, cae_admin",
)


def upgrade() -> None:
    op.execute(CREATE_ROLES_SQL)
    for stmt in GRANT_AUDIT_STATEMENTS:
        op.execute(stmt)
    op.execute(CREATE_TRIGGER_FUNC_SQL)
    for stmt in CREATE_TRIGGER_STATEMENTS:
        op.execute(stmt)


def downgrade() -> None:
    for stmt in DROP_TRIGGER_STATEMENTS:
        op.execute(stmt)
    for stmt in REVOKE_AUDIT_STATEMENTS:
        op.execute(stmt)
    # Roles intentionally retained on downgrade to avoid orphaning grants
    # held against other tables. Drop them manually if you really mean it.
