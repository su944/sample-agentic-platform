"""Resolve a selected tenant for an authenticated caller."""

from collections.abc import Sequence
from uuid import UUID

from fastapi import HTTPException

from agentic_platform.core.models.auth_models import AgenticPlatformAuth
from agentic_platform.core.tenant.models import TenantContext, TenantStatus
from agentic_platform.core.tenant.repository import get_membership


def authorize_tenant(auth: AgenticPlatformAuth | None, selections: Sequence[str]) -> TenantContext:
    if auth is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    if auth.type != "user" or auth.user is None or not auth.user.user_id:
        raise HTTPException(status_code=403, detail="A user identity is required for tenant access")
    if len(selections) != 1:
        raise HTTPException(status_code=400, detail="Exactly one X-Tenant-ID header is required")
    try:
        tenant_id = UUID(selections[0])
    except ValueError as error:
        raise HTTPException(status_code=400, detail="X-Tenant-ID must be a UUID") from error

    user_id = auth.user.user_id
    membership = get_membership(tenant_id, user_id)
    if (
        membership is None
        or membership.status != TenantStatus.ACTIVE
        or membership.tenant.status != TenantStatus.ACTIVE
    ):
        raise HTTPException(status_code=403, detail="Tenant access denied")

    return TenantContext(tenant_id=tenant_id, user_id=user_id, role=membership.role)
