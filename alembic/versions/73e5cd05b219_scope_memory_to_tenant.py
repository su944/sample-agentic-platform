"""Scope memory and sessions to tenants without claiming existing rows."""

from alembic import op
import sqlalchemy as sa

revision = "73e5cd05b219"
down_revision = "51b90f0ba646"
branch_labels = None
depends_on = None

_TABLES = ("session_context", "memory")
_SCOPE = """
    (current_setting('app.memory_scope', true) = 'legacy' AND tenant_id IS NULL)
    OR (
        current_setting('app.memory_scope', true) = 'tenant'
        AND tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid
        AND user_id = NULLIF(current_setting('app.user_id', true), '')
    )
"""


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(table, sa.Column("tenant_id", sa.Uuid(), nullable=True))
        op.create_foreign_key(f"fk_{table}_tenant", table, "tenant", ["tenant_id"], ["id"])
        op.create_check_constraint(f"{table}_tenant_owner_check", table, "tenant_id IS NULL OR user_id IS NOT NULL")
        op.create_index(f"ix_{table}_tenant_owner_session", table, ["tenant_id", "user_id", "session_id"])
        op.execute(f"CREATE POLICY memory_scope ON {table} USING ({_SCOPE}) WITH CHECK ({_SCOPE})")
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")

    op.add_column("session_context", sa.Column("row_id", sa.BigInteger(), sa.Identity(), nullable=False))
    op.add_column("session_context", sa.Column("revision", sa.BigInteger(), server_default="1", nullable=False))
    op.drop_constraint("session_context_pkey", "session_context", type_="primary")
    op.create_primary_key("session_context_pkey", "session_context", ["row_id"])
    op.create_index("ux_session_legacy", "session_context", ["session_id"], unique=True,
                    postgresql_where=sa.text("tenant_id IS NULL"))
    op.create_index("ux_session_tenant", "session_context", ["tenant_id", "session_id"], unique=True,
                    postgresql_where=sa.text("tenant_id IS NOT NULL"))


def downgrade() -> None:
    # Check every row, even when the migration role owns FORCE-RLS tables and
    # normally has no request context. PostgreSQL holds these locks until commit.
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM session_context WHERE tenant_id IS NOT NULL)
               OR EXISTS (SELECT 1 FROM memory WHERE tenant_id IS NOT NULL) THEN
                RAISE EXCEPTION 'Export and remove tenant memory rows before downgrading';
            END IF;
        END $$
    """)
    op.drop_index("ux_session_tenant", table_name="session_context")
    op.drop_index("ux_session_legacy", table_name="session_context")
    op.drop_constraint("session_context_pkey", "session_context", type_="primary")
    op.create_primary_key("session_context_pkey", "session_context", ["session_id"])
    op.drop_column("session_context", "revision")
    op.drop_column("session_context", "row_id")

    for table in reversed(_TABLES):
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY memory_scope ON {table}")
        op.drop_index(f"ix_{table}_tenant_owner_session", table_name=table)
        op.drop_constraint(f"{table}_tenant_owner_check", table, type_="check")
        op.drop_constraint(f"fk_{table}_tenant", table, type_="foreignkey")
        op.drop_column(table, "tenant_id")
