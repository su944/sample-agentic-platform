"""Create tenant and tenant_membership tables.

Revision ID: 51b90f0ba646
Revises: ceb61c324258
"""

from alembic import op
import sqlalchemy as sa

revision = "51b90f0ba646"
down_revision = "ceb61c324258"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tenant",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="active"),
        sa.CheckConstraint("status IN ('active', 'suspended')", name="tenant_status_check"),
    )
    op.create_table(
        "tenant_membership",
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenant.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("user_id", sa.Text(), primary_key=True),
        sa.Column("role", sa.Text(), nullable=False, server_default="member"),
        sa.Column("status", sa.Text(), nullable=False, server_default="active"),
        sa.CheckConstraint("role IN ('owner', 'admin', 'member')", name="tenant_membership_role_check"),
        sa.CheckConstraint("status IN ('active', 'suspended')", name="tenant_membership_status_check"),
    )
    op.create_index("ix_tenant_membership_user_id", "tenant_membership", ["user_id"])


def downgrade() -> None:
    op.drop_table("tenant_membership")
    op.drop_table("tenant")
