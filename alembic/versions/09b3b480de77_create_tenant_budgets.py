"""Store USD budget policies, monthly balances, and durable call receipts."""

from alembic import op
import sqlalchemy as sa

revision = "09b3b480de77"
down_revision = "961af5e6b784"
branch_labels = None
depends_on = None

money = sa.Numeric(30, 0)


def upgrade() -> None:
    op.create_table(
        "tenant_budget_policy",
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenant.id"), primary_key=True),
        sa.Column("monthly_limit_nusd", money, nullable=False),
        sa.Column("currency", sa.Text(), nullable=False, server_default="USD"),
        sa.Column("warning_percent", sa.Integer(), nullable=False, server_default="80"),
        sa.CheckConstraint("currency = 'USD' AND monthly_limit_nusd >= 0 AND warning_percent BETWEEN 1 AND 100",
                           name="tenant_budget_policy_valid"),
    )
    op.create_table(
        "model_budget_price",
        sa.Column("provider", sa.Text(), primary_key=True),
        sa.Column("model", sa.Text(), primary_key=True),
        sa.Column("operation", sa.Text(), primary_key=True),
        sa.Column("input_nusd_per_token", money, nullable=False),
        sa.Column("output_nusd_per_token", money, nullable=False),
        sa.Column("token_ceiling", sa.BigInteger(), nullable=False),
        sa.Column("trust_response_cost", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.CheckConstraint(
            "operation IN ('chat', 'embedding') AND token_ceiling > 0 AND input_nusd_per_token >= 0 "
            "AND output_nusd_per_token >= 0 AND (input_nusd_per_token > 0 OR output_nusd_per_token > 0)",
            name="model_budget_price_valid",
        ),
    )
    op.create_table(
        "tenant_budget_period",
        sa.Column("tenant_id", sa.Uuid(), sa.ForeignKey("tenant_budget_policy.tenant_id"), primary_key=True),
        sa.Column("month", sa.Date(), primary_key=True),
        sa.Column("consumed_nusd", money, nullable=False, server_default="0"),
        sa.Column("reserved_nusd", money, nullable=False, server_default="0"),
        sa.Column("rejections", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("reconciliation_failures", sa.BigInteger(), nullable=False, server_default="0"),
        sa.CheckConstraint("consumed_nusd >= 0 AND reserved_nusd >= 0 AND EXTRACT(DAY FROM month) = 1",
                           name="tenant_budget_period_valid"),
    )
    op.create_table(
        "tenant_budget_reservation",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("month", sa.Date(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("operation", sa.Text(), nullable=False),
        sa.Column("input_nusd_per_token", money, nullable=False),
        sa.Column("output_nusd_per_token", money, nullable=False),
        sa.Column("trust_response_cost", sa.Boolean(), nullable=False),
        sa.Column("estimate_nusd", money, nullable=False),
        sa.Column("actual_nusd", money),
        sa.Column("cost_source", sa.Text()),
        sa.Column("provider_request_id", sa.String(128)),
        sa.Column("state", sa.Text(), nullable=False, server_default="RESERVED"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("dispatched_at", sa.DateTime(timezone=True)),
        sa.Column("finalized_at", sa.DateTime(timezone=True)),
        sa.ForeignKeyConstraint(["tenant_id", "month"], ["tenant_budget_period.tenant_id", "tenant_budget_period.month"]),
        sa.CheckConstraint(
            "estimate_nusd >= 0 AND ((state = 'RESERVED' AND actual_nusd IS NULL AND finalized_at IS NULL) "
            "OR (state = 'UNKNOWN' AND dispatched_at IS NOT NULL AND actual_nusd IS NULL AND finalized_at IS NULL) "
            "OR (state = 'RELEASED' AND dispatched_at IS NULL AND actual_nusd IS NULL AND finalized_at IS NOT NULL) "
            "OR (state = 'SETTLED' AND dispatched_at IS NOT NULL AND actual_nusd IS NOT NULL AND actual_nusd >= 0 "
            "AND cost_source IS NOT NULL AND finalized_at IS NOT NULL))",
            name="tenant_budget_reservation_state_valid",
        ),
    )
    op.create_index("ix_budget_outstanding", "tenant_budget_reservation", ["tenant_id", "created_at"],
                    postgresql_where=sa.text("state IN ('RESERVED', 'UNKNOWN')"))


def downgrade() -> None:
    # Stop concurrent writers, then refuse to discard the only record of
    # potentially billable calls or historical expenditure.
    op.execute("LOCK TABLE tenant_budget_reservation IN ACCESS EXCLUSIVE MODE")
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM tenant_budget_reservation) THEN
                RAISE EXCEPTION 'Export and remove budget receipts before downgrading';
            END IF;
        END $$
    """)
    op.drop_table("tenant_budget_reservation")
    op.drop_table("tenant_budget_period")
    op.drop_table("model_budget_price")
    op.drop_table("tenant_budget_policy")
