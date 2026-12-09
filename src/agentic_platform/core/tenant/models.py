"""Tenant membership and verified request identity."""

from dataclasses import dataclass
from enum import Enum
from uuid import UUID


class TenantRole(str, Enum):
    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"


class TenantStatus(str, Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"


@dataclass(frozen=True)
class Tenant:
    id: UUID
    name: str
    status: TenantStatus


@dataclass(frozen=True)
class TenantMembership:
    tenant: Tenant
    user_id: str
    role: TenantRole
    status: TenantStatus


@dataclass(frozen=True)
class TenantContext:
    tenant_id: UUID
    user_id: str
    role: TenantRole
