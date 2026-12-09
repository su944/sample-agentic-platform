"""Read memberships using the platform PostgreSQL writer endpoint."""

from uuid import UUID

from sqlalchemy import Uuid, bindparam, text

from agentic_platform.core.tenant.models import Tenant, TenantMembership, TenantRole, TenantStatus

_MEMBERSHIP = text("""
    SELECT tenant.id, tenant.name, tenant.status AS tenant_status,
           membership.user_id, membership.role, membership.status AS membership_status
    FROM tenant_membership AS membership
    JOIN tenant ON tenant.id = membership.tenant_id
    WHERE membership.tenant_id = :tenant_id AND membership.user_id = :user_id
""").bindparams(bindparam("tenant_id", type_=Uuid())).columns(id=Uuid())


def get_membership(tenant_id: UUID, user_id: str) -> TenantMembership | None:
    # Load the existing engine lazily so services without tenant mode don't require a DB.
    # Use the writer endpoint so a replica cannot return a stale membership after suspension.
    from agentic_platform.core.db.postgres import write_postgres_db

    with write_postgres_db.connect() as connection:
        row = connection.execute(
            _MEMBERSHIP, {"tenant_id": tenant_id, "user_id": user_id}
        ).mappings().one_or_none()

    if row is None:
        return None
    return TenantMembership(
        tenant=Tenant(row["id"], row["name"], TenantStatus(row["tenant_status"])),
        user_id=row["user_id"],
        role=TenantRole(row["role"]),
        status=TenantStatus(row["membership_status"]),
    )
