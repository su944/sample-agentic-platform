"""Budget ledger operations inside the shared model quota transaction."""

from dataclasses import dataclass
from datetime import timedelta, timezone
from math import ceil

from fastapi import HTTPException
from sqlalchemy import text


@dataclass(frozen=True)
class ModelCall:
    provider: str
    model: str
    operation: str = "chat"


@dataclass(frozen=True)
class CostEvidence:
    input_tokens: int | None = None
    output_tokens: int | None = None
    response_cost_nusd: int | None = None
    provider_request_id: str | None = None


class BudgetExceeded(HTTPException):
    def __init__(self, retry_after: int):
        self.retry_after = retry_after
        super().__init__(status_code=429, detail="Tenant monthly budget exhausted",
                         headers={"Retry-After": str(retry_after)})


class BudgetUnavailable(HTTPException):
    def __init__(self):
        super().__init__(status_code=503, detail="Tenant budget policy or model price unavailable")


def month_start(now):
    return now.astimezone(timezone.utc).date().replace(day=1)


def reserve(conn, tenant, reservation_id, call, now, token_bound):
    """Return a rejection to commit its metric, or reserve before dispatch."""
    limit = conn.scalar(text("""
        SELECT monthly_limit_nusd FROM tenant_budget_policy WHERE tenant_id = :tenant FOR SHARE
    """), {"tenant": tenant})
    price = conn.execute(text("""
        SELECT input_nusd_per_token, output_nusd_per_token, token_ceiling, trust_response_cost
        FROM model_budget_price WHERE provider = :provider AND model = :model AND operation = :operation
    """), {"provider": call.provider, "model": call.model, "operation": call.operation}).mappings().one_or_none()
    if limit is None or price is None or token_bound < price["token_ceiling"]:
        raise BudgetUnavailable()
    month = month_start(now)
    estimate = price["token_ceiling"] * max(price["input_nusd_per_token"], price["output_nusd_per_token"])
    key = {"tenant": tenant, "month": month}
    conn.execute(text("""
        INSERT INTO tenant_budget_period (tenant_id, month) VALUES (:tenant, :month)
        ON CONFLICT DO NOTHING
    """), key)
    updated = conn.execute(text("""
        UPDATE tenant_budget_period SET reserved_nusd = reserved_nusd + :estimate
        WHERE tenant_id = :tenant AND month = :month
          AND consumed_nusd + reserved_nusd + :estimate <= :limit
    """), {**key, "estimate": estimate, "limit": limit})
    if updated.rowcount != 1:
        conn.execute(text("""
            UPDATE tenant_budget_period SET rejections = rejections + 1
            WHERE tenant_id = :tenant AND month = :month
        """), key)
        boundary = now.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        next_month = (boundary + timedelta(days=32)).replace(day=1)
        return BudgetExceeded(max(1, ceil((next_month - now).total_seconds())))
    conn.execute(text("""
        INSERT INTO tenant_budget_reservation (
            id, tenant_id, month, provider, model, operation, estimate_nusd,
            input_nusd_per_token, output_nusd_per_token, trust_response_cost
        ) VALUES (:id, :tenant, :month, :provider, :model, :operation, :estimate,
                  :input_nusd_per_token, :output_nusd_per_token, :trust_response_cost)
    """), {**key, "id": reservation_id, "provider": call.provider, "model": call.model, "operation": call.operation,
           "estimate": estimate, **price})
    return None


def dispatch(conn, tenant, reservation_id):
    result = conn.execute(text("""
        UPDATE tenant_budget_reservation SET dispatched_at = clock_timestamp()
        WHERE tenant_id = :tenant AND id = :id AND state = 'RESERVED' AND dispatched_at IS NULL
    """), {"tenant": tenant, "id": reservation_id})
    if result.rowcount != 1:
        raise BudgetUnavailable()


def reconcile(conn, tenant, reservation_id, evidence=None, *, operator_cost=None, release=False):
    """Settle at most once. Uncertain dispatched calls continue reserving funds."""
    key = {"tenant": tenant, "id": reservation_id}
    row = conn.execute(text("""
        SELECT * FROM tenant_budget_reservation WHERE tenant_id = :tenant AND id = :id FOR UPDATE
    """), key).mappings().one_or_none()
    if row is None or row["state"] in ("SETTLED", "RELEASED"):
        return None

    actual, source = None, None
    if row["dispatched_at"] is None:
        if not release:
            return None
        state = "RELEASED"
    elif release:
        return None
    else:
        state = "SETTLED"
        if operator_cost is not None:
            actual, source = operator_cost, "operator"
        elif evidence is not None:
            if row["trust_response_cost"] and evidence.response_cost_nusd is not None:
                actual, source = evidence.response_cost_nusd, "response_cost"
            elif evidence.input_tokens is not None and evidence.output_tokens is not None:
                actual = (evidence.input_tokens * row["input_nusd_per_token"]
                          + evidence.output_tokens * row["output_nusd_per_token"])
                source = "configured_tariff"
        if actual is None:
            if row["state"] == "UNKNOWN":
                return None
            state = "UNKNOWN"
    finalized = state in ("SETTLED", "RELEASED")
    reference = evidence.provider_request_id if evidence is not None else None
    conn.execute(text("""
        UPDATE tenant_budget_reservation
        SET state = :state, actual_nusd = :actual, cost_source = :source,
            provider_request_id = COALESCE(:reference, provider_request_id),
            finalized_at = CASE WHEN :finalized THEN clock_timestamp() ELSE NULL END
        WHERE tenant_id = :tenant AND id = :id
    """), {**key, "state": state, "actual": actual, "source": source, "finalized": finalized, "reference": reference})
    conn.execute(text("""
        UPDATE tenant_budget_period
        SET reserved_nusd = reserved_nusd - :released, consumed_nusd = consumed_nusd + :actual,
            reconciliation_failures = reconciliation_failures + :failure
        WHERE tenant_id = :tenant AND month = :month
    """), {"tenant": tenant, "month": row["month"], "released": row["estimate_nusd"] if finalized else 0,
           "actual": actual or 0, "failure": int(state == "UNKNOWN")})
    return state


def status(conn, tenant, now):
    month = month_start(now)
    result = conn.execute(text("""
        SELECT policy.currency, policy.monthly_limit_nusd, policy.warning_percent,
               COALESCE(period.consumed_nusd, 0) AS consumed_nusd,
               COALESCE(period.reserved_nusd, 0) AS reserved_nusd,
               COALESCE(period.rejections, 0) AS rejections,
               COALESCE(period.reconciliation_failures, 0) AS reconciliation_failures,
               (SELECT count(*) FROM tenant_budget_reservation
                WHERE tenant_id = :tenant AND state IN ('RESERVED', 'UNKNOWN')) AS outstanding_reservations
        FROM tenant_budget_policy AS policy
        LEFT JOIN tenant_budget_period AS period ON period.tenant_id = policy.tenant_id AND period.month = :month
        WHERE policy.tenant_id = :tenant
    """), {"tenant": tenant, "month": month}).mappings().one_or_none()
    if result is None:
        raise BudgetUnavailable()
    metrics = {key: value if key == "currency" else int(value) for key, value in result.items()}
    exposure = metrics["consumed_nusd"] + metrics["reserved_nusd"]
    limit = metrics["monthly_limit_nusd"]
    return {
        **metrics,
        "month": month.isoformat(),
        "available_nusd": max(0, limit - exposure),
        "warning": exposure * 100 >= limit * metrics["warning_percent"],
    }
