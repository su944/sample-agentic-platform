"""Exercise quota locking and migration on disposable PostgreSQL."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text

from agentic_platform.core.quota import store

MIGRATIONS = Path(__file__).resolve().parents[3] / "alembic" / "versions"


def migration(name, connection):
    spec = importlib.util.spec_from_file_location(name, MIGRATIONS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = Operations(MigrationContext.configure(connection))
    return module


@pytest.fixture
def database(monkeypatch):
    url = os.getenv("TEST_TENANT_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_TENANT_DATABASE_URL to disposable PostgreSQL")
    admin = create_engine(url)
    schema = f"test_quota_{uuid4().hex[:10]}"
    tenant_a, tenant_b = uuid4(), uuid4()
    engine = None
    try:
        with admin.begin() as conn:
            conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
            conn.exec_driver_sql(f"SET LOCAL search_path = {schema}, public")
            migration("51b90f0ba646_create_tenant_memberships", conn).upgrade()
            migration("961af5e6b784_create_tenant_quotas", conn).upgrade()
            for tenant in (tenant_a, tenant_b):
                conn.execute(text("INSERT INTO tenant (id, name) VALUES (:tenant, 'quota test')"), {"tenant": tenant})
                conn.execute(text("""
                    INSERT INTO tenant_quota_policy (
                        tenant_id, request_limit, request_window_seconds,
                        concurrency_limit, lease_seconds, token_limit, token_window_seconds, tokens_per_call
                    ) VALUES (:tenant, 2, 3600, 1, 60, 100, 3600, 60)
                """), {"tenant": tenant})
        engine = create_engine(url, connect_args={"options": f"-c search_path={schema},public"})
        monkeypatch.setattr(store, "writer", lambda: engine)
        yield engine, tenant_a, tenant_b
    finally:
        if engine is not None:
            engine.dispose()
        with admin.begin() as conn:
            conn.exec_driver_sql(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        admin.dispose()


def test_request_windows_and_tenants_are_independent(database):
    engine, a, b = database
    for _ in range(2):
        store.release_execution(store.acquire_execution(a))
    with pytest.raises(store.QuotaExceeded, match="request quota") as caught:
        store.acquire_execution(a)
    assert 1 <= caught.value.retry_after <= 3600
    store.release_execution(store.acquire_execution(b))
    with engine.begin() as conn:
        # Simulate rollover deterministically without sleeping an hour.
        conn.execute(text("""
            UPDATE tenant_quota_window SET starts_at = starts_at - interval '1 hour'
            WHERE tenant_id = :tenant AND kind = 'request'
        """), {"tenant": a})
    store.release_execution(store.acquire_execution(a))


def race(operation, tenant):
    barrier = Barrier(2)

    def compete():
        barrier.wait(timeout=5)
        try:
            return operation(tenant)
        except store.QuotaExceeded:
            return None

    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(compete) for _ in range(2)]
        return [future.result(timeout=10) for future in futures]


def test_last_permit_is_atomic_and_expired_permits_cannot_renew(database):
    engine, a, b = database
    results = race(store.acquire_execution, a)
    assert results.count(None) == 1
    permit = next(item for item in results if item is not None)
    assert store.renew_execution(permit)
    with pytest.raises(store.QuotaExceeded, match="concurrency quota"):
        store.acquire_execution(a)
    store.release_execution(store.acquire_execution(b))

    with engine.begin() as conn:
        conn.execute(text("UPDATE tenant_execution_lease SET expires_at = clock_timestamp() - interval '1 second'"))
    assert not store.renew_execution(permit)
    replacement = store.acquire_execution(a)
    store.release_execution(permit)
    store.release_execution(permit)
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT count(*) FROM tenant_execution_lease")) == 1
    store.release_execution(replacement)


def test_token_race_refund_and_unknown_usage(database):
    engine, a, b = database
    results = race(store.reserve_tokens, a)
    assert results.count(None) == 1
    reservation = next(item for item in results if item is not None)
    independent = store.reserve_tokens(b)
    store.settle_tokens(reservation, 20)
    store.settle_tokens(reservation, 0)  # Duplicate reconciliation cannot refund twice.
    unknown = store.reserve_tokens(a)
    store.settle_tokens(unknown, None)
    store.settle_tokens(independent, 101)  # Provider overage remains visible.
    with engine.connect() as conn:
        amounts = dict(conn.execute(text("""
            SELECT tenant_id, amount FROM tenant_quota_window WHERE kind = 'token'
        """)).all())
    assert amounts == {a: 80, b: 101}
    with pytest.raises(store.QuotaExceeded, match="token quota"):
        store.reserve_tokens(a)
    with pytest.raises(store.QuotaExceeded, match="token quota"):
        store.reserve_tokens(b)


def test_migration_downgrade_preserves_tenant_registry(database):
    engine, _, _ = database
    with engine.begin() as conn:
        migration("961af5e6b784_create_tenant_quotas", conn).downgrade()
        assert conn.scalar(text("SELECT to_regclass('tenant_quota_policy')")) is None
        assert conn.scalar(text("SELECT count(*) FROM tenant")) == 2
