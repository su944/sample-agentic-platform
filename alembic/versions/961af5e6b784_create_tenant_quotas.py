"""Add durable tenant quota policy, fixed windows, leases and reservations."""

from alembic import op
import sqlalchemy as sa

revision = "961af5e6b784"
down_revision = "73e5cd05b219"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tenant_quota_policy",
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenant.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("request_limit", sa.BigInteger(), nullable=False),
        sa.Column("request_window_seconds", sa.Integer(), nullable=False),
        sa.Column("concurrency_limit", sa.Integer(), nullable=False),
        sa.Column("lease_seconds", sa.Integer(), nullable=False, server_default="60"),
        sa.Column("token_limit", sa.BigInteger(), nullable=False),
        sa.Column("token_window_seconds", sa.Integer(), nullable=False),
        sa.Column("tokens_per_call", sa.BigInteger(), nullable=False),
        sa.CheckConstraint(
            "request_limit > 0 AND request_window_seconds BETWEEN 1 AND 2678400 "
            "AND concurrency_limit > 0 AND lease_seconds BETWEEN 3 AND 3600 "
            "AND token_limit > 0 AND token_window_seconds BETWEEN 1 AND 2678400 "
            "AND tokens_per_call BETWEEN 1 AND token_limit",
            name="tenant_quota_policy_positive",
        ),
    )
    op.create_table(
        "tenant_quota_window",
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenant_quota_policy.tenant_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("kind", sa.Text(), primary_key=True),
        sa.Column("starts_at", sa.DateTime(timezone=True), primary_key=True),
        sa.Column("window_seconds", sa.Integer(), primary_key=True),
        sa.Column("amount", sa.BigInteger(), nullable=False),
        sa.CheckConstraint("kind IN ('request', 'token') AND amount >= 0 AND window_seconds > 0",
                           name="tenant_quota_window_valid"),
    )
    op.create_table(
        "tenant_execution_lease",
        sa.Column("lease_id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenant_quota_policy.tenant_id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_tenant_execution_lease_expiry", "tenant_execution_lease", ["tenant_id", "expires_at"])
    op.create_table(
        "tenant_token_reservation",
        sa.Column("reservation_id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False, server_default="token"),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_seconds", sa.Integer(), nullable=False),
        sa.Column("reserved", sa.BigInteger(), nullable=False),
        sa.CheckConstraint("kind = 'token' AND reserved > 0", name="tenant_token_reservation_valid"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "kind", "starts_at", "window_seconds"],
            ["tenant_quota_window.tenant_id", "tenant_quota_window.kind",
             "tenant_quota_window.starts_at", "tenant_quota_window.window_seconds"],
            ondelete="CASCADE",
        ),
    )
    op.create_index(
        "ix_tenant_token_reservation_window", "tenant_token_reservation",
        ["tenant_id", "kind", "starts_at", "window_seconds"],
    )


def downgrade() -> None:
    op.drop_table("tenant_token_reservation")
    op.drop_table("tenant_execution_lease")
    op.drop_table("tenant_quota_window")
    op.drop_table("tenant_quota_policy")
