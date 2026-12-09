"""Exercise the tenant revision and repository on disposable PostgreSQL."""

import importlib.util
from pathlib import Path
import os
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from agentic_platform.core.tenant.models import TenantRole, TenantStatus
from agentic_platform.core.tenant.repository import get_membership


def test_tenant_schema_and_repository(monkeypatch):
    url = os.getenv("TEST_TENANT_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_TENANT_DATABASE_URL to disposable PostgreSQL")
    from agentic_platform.core.db import postgres

    path = Path(__file__).resolve().parents[3] / "alembic" / "versions" / "51b90f0ba646_create_tenant_memberships.py"
    spec = importlib.util.spec_from_file_location("tenant_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine(url)
    tenant_a, tenant_b = uuid4(), uuid4()
    with engine.connect() as connection, connection.begin() as transaction:
        operations = Operations(MigrationContext.configure(connection))
        monkeypatch.setattr(migration, "op", operations)
        migration.upgrade()
        connection.execute(text("INSERT INTO tenant (id, name) VALUES (:a, 'A'), (:b, 'B')"),
                           {"a": tenant_a, "b": tenant_b})
        connection.execute(text("""
            INSERT INTO tenant_membership (tenant_id, user_id, role, status)
            VALUES (:a, 'same-user', 'admin', 'active'), (:b, 'same-user', 'member', 'suspended')
        """), {"a": tenant_a, "b": tenant_b})

        class BoundEngine:
            def connect(self):
                from contextlib import nullcontext
                return nullcontext(connection)

        monkeypatch.setattr(postgres, "write_postgres_db", BoundEngine())
        assert get_membership(tenant_a, "same-user").role == TenantRole.ADMIN
        assert get_membership(tenant_b, "same-user").status == TenantStatus.SUSPENDED
        assert get_membership(tenant_a, "another-user") is None
        with pytest.raises(IntegrityError), connection.begin_nested():
            connection.execute(text("""
                INSERT INTO tenant_membership (tenant_id, user_id, role)
                VALUES (:a, 'invalid-user', 'superadmin')
            """), {"a": tenant_a})
        migration.downgrade()
        assert connection.execute(text("SELECT to_regclass('tenant')")).scalar() is None
        transaction.rollback()
    engine.dispose()
