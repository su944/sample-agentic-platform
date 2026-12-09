"""Atomic quota transactions on the platform's PostgreSQL writer."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil
from uuid import UUID, uuid4

from fastapi import HTTPException
from sqlalchemy import text

from agentic_platform.core.budget import ledger


@dataclass(frozen=True)
class Permit:
    tenant_id: UUID
    id: UUID
    lease_seconds: int


@dataclass(frozen=True)
class Reservation:
    tenant_id: UUID
    id: UUID
    billable: bool = False


class QuotaExceeded(HTTPException):
    def __init__(self, resource: str, retry_after: int):
        self.retry_after = retry_after
        super().__init__(
            status_code=429,
            detail=f"Tenant {resource} quota exceeded",
            headers={"Retry-After": str(retry_after)},
        )


class QuotaUnavailable(HTTPException):
    def __init__(self):
        super().__init__(status_code=503, detail="Tenant quota policy unavailable")


def writer():
    from agentic_platform.core.db.postgres import write_postgres_db

    return write_postgres_db


def _locked_policy(connection, tenant_id):
    policy = connection.execute(text("""
        SELECT * FROM tenant_quota_policy WHERE tenant_id = :tenant FOR UPDATE
    """), {"tenant": tenant_id}).mappings().one_or_none()
    if policy is None:
        raise QuotaUnavailable()
    # Read the actual database time after acquiring the lock.
    return policy, connection.scalar(text("SELECT clock_timestamp()"))


def _retry(now, expires):
    return max(1, ceil((expires - now).total_seconds()))


def _charge_window(connection, tenant, kind, now, seconds, amount, limit):
    start = datetime.fromtimestamp(int(now.timestamp()) // seconds * seconds, timezone.utc)
    key = {"tenant": tenant, "kind": kind, "start": start, "seconds": seconds}
    used = connection.scalar(text("""
        SELECT amount FROM tenant_quota_window
        WHERE tenant_id = :tenant AND kind = :kind AND starts_at = :start AND window_seconds = :seconds
    """), key) or 0
    if used + amount > limit:
        raise QuotaExceeded(kind, _retry(now, start + timedelta(seconds=seconds)))
    connection.execute(text("""
        INSERT INTO tenant_quota_window (tenant_id, kind, starts_at, window_seconds, amount)
        VALUES (:tenant, :kind, :start, :seconds, :amount)
        ON CONFLICT (tenant_id, kind, starts_at, window_seconds)
        DO UPDATE SET amount = tenant_quota_window.amount + EXCLUDED.amount
    """), {**key, "amount": amount})
    return start


def acquire_execution(tenant_id: UUID) -> Permit:
    with writer().begin() as conn:
        policy, now = _locked_policy(conn, tenant_id)
        key = {"tenant": tenant_id, "now": now}
        conn.execute(text("""
            DELETE FROM tenant_execution_lease WHERE tenant_id = :tenant AND expires_at <= :now
        """), key)
        active, first_expiry = conn.execute(text("""
            SELECT count(*), min(expires_at) FROM tenant_execution_lease WHERE tenant_id = :tenant
        """), {"tenant": tenant_id}).one()
        if active >= policy["concurrency_limit"]:
            raise QuotaExceeded("concurrency", _retry(now, first_expiry))
        _charge_window(conn, tenant_id, "request", now, policy["request_window_seconds"], 1, policy["request_limit"])
        permit = Permit(tenant_id, uuid4(), policy["lease_seconds"])
        conn.execute(text("""
            INSERT INTO tenant_execution_lease (tenant_id, lease_id, expires_at)
            VALUES (:tenant, :id, :expires)
        """), {"tenant": tenant_id, "id": permit.id, "expires": now + timedelta(seconds=permit.lease_seconds)})
        return permit


def renew_execution(permit: Permit) -> bool:
    with writer().begin() as conn:
        _, now = _locked_policy(conn, permit.tenant_id)
        result = conn.execute(text("""
            UPDATE tenant_execution_lease SET expires_at = :expires
            WHERE tenant_id = :tenant AND lease_id = :id AND expires_at > :now
        """), {
            "tenant": permit.tenant_id, "id": permit.id, "now": now,
            "expires": now + timedelta(seconds=permit.lease_seconds),
        })
        return result.rowcount == 1


def release_execution(permit: Permit) -> None:
    with writer().begin() as conn:
        conn.execute(text("""
            DELETE FROM tenant_execution_lease WHERE tenant_id = :tenant AND lease_id = :id
        """), {"tenant": permit.tenant_id, "id": permit.id})


def reserve_tokens(tenant_id: UUID, call: ledger.ModelCall | None = None) -> Reservation:
    reservation = Reservation(tenant_id, uuid4(), billable=call is not None)
    with writer().begin() as conn:
        policy, now = _locked_policy(conn, tenant_id)
        seconds, amount = policy["token_window_seconds"], policy["tokens_per_call"]
        rejection = ledger.reserve(conn, tenant_id, reservation.id, call, now, amount) if call else None
        if rejection is None:
            start = _charge_window(conn, tenant_id, "token", now, seconds, amount, policy["token_limit"])
            conn.execute(text("""
                INSERT INTO tenant_token_reservation (reservation_id, tenant_id, starts_at, window_seconds, reserved)
                VALUES (:id, :tenant, :start, :seconds, :amount)
            """), {"id": reservation.id, "tenant": tenant_id, "start": start, "seconds": seconds, "amount": amount})
    if rejection is not None:
        raise rejection
    return reservation


def mark_dispatched(reservation: Reservation) -> None:
    if reservation.billable:
        with writer().begin() as conn:
            ledger.dispatch(conn, reservation.tenant_id, reservation.id)


def settle_tokens(
    reservation: Reservation, actual: int | None, evidence: ledger.CostEvidence | None = None,
    *, operator_cost: int | None = None, release: bool = False,
) -> str | None:
    """Settle the two receipts atomically; unresolved money stays reserved."""
    with writer().begin() as conn:
        # Serialize with admission when a quota policy exists. Deleting that
        # policy must not prevent settling historical monetary receipts.
        conn.execute(text("SELECT tenant_id FROM tenant_quota_policy WHERE tenant_id = :tenant FOR UPDATE"),
                     {"tenant": reservation.tenant_id})
        state = None
        if reservation.billable:
            state = ledger.reconcile(
                conn, reservation.tenant_id, reservation.id, evidence, operator_cost=operator_cost, release=release,
            )
            if state is None or (state == "UNKNOWN" and actual is None):
                return state
        row = conn.execute(text("""
            DELETE FROM tenant_token_reservation
            WHERE tenant_id = :tenant AND reservation_id = :id
            RETURNING starts_at, window_seconds, reserved
        """), {"tenant": reservation.tenant_id, "id": reservation.id}).one_or_none()
        if row is None or (actual is None and state != "RELEASED"):
            return state
        conn.execute(text("""
            UPDATE tenant_quota_window SET amount = amount + :delta
            WHERE tenant_id = :tenant AND kind = 'token'
              AND starts_at = :start AND window_seconds = :seconds
        """), {
            "delta": (actual or 0) - row.reserved, "tenant": reservation.tenant_id,
            "start": row.starts_at, "seconds": row.window_seconds,
        })
        return state
