"""Exercise the monetary ledger with real PostgreSQL transactions."""

import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from agentic_platform.core.budget import ledger
from agentic_platform.core.quota import store

CALL = ledger.ModelCall("litellm", "chat-model")
MIGRATIONS = Path(__file__).resolve().parents[3] / "alembic" / "versions"


def migration(name, conn):
    spec = importlib.util.spec_from_file_location(name, MIGRATIONS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = Operations(MigrationContext.configure(conn))
    return module


@pytest.fixture
def database(monkeypatch):
    url = os.getenv("TEST_TENANT_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_TENANT_DATABASE_URL to disposable PostgreSQL")
    admin = create_engine(url)
    schema = f"test_budget_{uuid4().hex[:10]}"
    engine = None
    tenants = (uuid4(), uuid4())
    try:
        with admin.begin() as conn:
            conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
            conn.exec_driver_sql(f"SET LOCAL search_path = {schema}, public")
            for name in (
                "51b90f0ba646_create_tenant_memberships",
                "961af5e6b784_create_tenant_quotas",
                "09b3b480de77_create_tenant_budgets",
            ):
                migration(name, conn).upgrade()
            for tenant in tenants:
                conn.execute(text("INSERT INTO tenant (id, name) VALUES (:tenant, 'test tenant')"), {"tenant": tenant})
                conn.execute(text("""
                    INSERT INTO tenant_quota_policy (
                        tenant_id, request_limit, request_window_seconds,
                        concurrency_limit, token_limit, token_window_seconds, tokens_per_call
                    ) VALUES (:tenant, 10, 3600, 5, 1000, 3600, 10)
                """), {"tenant": tenant})
                conn.execute(text("""
                    INSERT INTO tenant_budget_policy (tenant_id, monthly_limit_nusd)
                    VALUES (:tenant, 100)
                """), {"tenant": tenant})
            conn.execute(text("""
                INSERT INTO model_budget_price VALUES ('litellm', 'chat-model', 'chat', 5, 10, 10, true)
            """))
        engine = create_engine(url, connect_args={"options": f"-c search_path={schema},public"})
        monkeypatch.setattr(store, "writer", lambda: engine)
        yield engine, tenants
    finally:
        if engine is not None:
            engine.dispose()
        with admin.begin() as conn:
            conn.exec_driver_sql(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        admin.dispose()


def current(engine, tenant, now=None):
    with engine.connect() as conn:
        return ledger.status(conn, tenant, now or conn.scalar(text("SELECT clock_timestamp()")))


def test_budget_race_and_tenant_independence(database):
    engine, (a, b) = database
    gate = Barrier(2)

    def compete():
        gate.wait(timeout=5)
        try:
            return store.reserve_tokens(a, CALL)
        except ledger.BudgetExceeded as error:
            return error

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(compete) for _ in range(2)]
        outcomes = [item.result(timeout=10) for item in futures]
    assert sum(isinstance(outcome, store.Reservation) for outcome in outcomes) == 1
    rejection = next(item for item in outcomes if isinstance(item, ledger.BudgetExceeded))
    assert int(rejection.headers["Retry-After"]) > 0
    assert current(engine, a)["reserved_nusd"] == 100
    assert current(engine, a)["rejections"] == 1
    assert current(engine, a)["available_nusd"] == 0
    assert current(engine, b)["available_nusd"] == 100
    store.reserve_tokens(b, CALL)
    assert current(engine, b)["reserved_nusd"] == 100
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT amount FROM tenant_quota_window WHERE tenant_id = :a"), {"a": a}) == 10


def test_settlement_refund_and_duplicate(database):
    engine, (a, _) = database
    receipt = store.reserve_tokens(a, CALL)
    store.mark_dispatched(receipt)
    assert store.settle_tokens(receipt, 5, ledger.CostEvidence(4, 1)) == "SETTLED"
    assert store.settle_tokens(receipt, 0, operator_cost=0) is None
    result = current(engine, a)
    assert (result["consumed_nusd"], result["reserved_nusd"], result["available_nusd"]) == (30, 0, 70)
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT amount FROM tenant_quota_window WHERE tenant_id = :a"), {"a": a}) == 5


def test_crash_release_and_unknown_charges(database):
    engine, (a, _) = database
    never_sent = store.reserve_tokens(a, CALL)
    assert store.settle_tokens(never_sent, None, release=True) == "RELEASED"
    with pytest.raises(ledger.BudgetUnavailable):
        store.mark_dispatched(never_sent)

    possibly_sent = store.reserve_tokens(a, CALL)
    store.mark_dispatched(possibly_sent)
    assert store.settle_tokens(possibly_sent, None, release=True) is None
    with pytest.raises(ledger.BudgetExceeded):
        store.reserve_tokens(a, CALL)
    assert store.settle_tokens(
        possibly_sent, None, ledger.CostEvidence(provider_request_id="request-a")
    ) == "UNKNOWN"
    assert current(engine, a)["outstanding_reservations"] == 1
    assert current(engine, a)["reconciliation_failures"] == 1
    assert store.settle_tokens(possibly_sent, None) is None
    assert current(engine, a)["reconciliation_failures"] == 1
    assert current(engine, a)["reserved_nusd"] == 100
    assert store.settle_tokens(possibly_sent, None, operator_cost=25) == "SETTLED"
    assert current(engine, a)["consumed_nusd"] == 25


def test_actual_overage_and_late_settlement_preserve_admission_month(database, monkeypatch):
    engine, (a, _) = database
    locked_policy = store._locked_policy
    january = datetime(2026, 1, 31, 23, 59, 59, tzinfo=timezone.utc)
    february = datetime(2026, 2, 1, tzinfo=timezone.utc)
    now = january

    def lock_and_get_clock(conn, tenant):
        policy, _ = locked_policy(conn, tenant)
        return policy, now

    monkeypatch.setattr(store, "_locked_policy", lock_and_get_clock)
    older = store.reserve_tokens(a, CALL)
    store.mark_dispatched(older)
    now = february
    store.reserve_tokens(a, CALL)
    assert current(engine, a, february)["outstanding_reservations"] == 2
    assert store.settle_tokens(older, 2, ledger.CostEvidence(1, 1, response_cost_nusd=150)) == "SETTLED"
    assert current(engine, a, january)["consumed_nusd"] == 150
    assert current(engine, a, january)["available_nusd"] == 0
    assert current(engine, a, february)["consumed_nusd"] == 0
    assert current(engine, a, february)["reserved_nusd"] == 100


def test_token_denial_rolls_back_money_reservation_and_unpriced_models_fail_closed(database):
    engine, (a, _) = database
    with engine.begin() as conn:
        conn.execute(text("UPDATE tenant_quota_policy SET token_limit = 10 WHERE tenant_id = :a"), {"a": a})
    token_only = store.reserve_tokens(a)
    with pytest.raises(store.QuotaExceeded, match="token quota"):
        store.reserve_tokens(a, CALL)
    assert current(engine, a)["reserved_nusd"] == 0
    assert current(engine, a)["outstanding_reservations"] == 0
    store.settle_tokens(token_only, 0)
    with pytest.raises(ledger.BudgetUnavailable):
        store.reserve_tokens(a, ledger.ModelCall("litellm", "not-configured"))
    assert current(engine, a)["reserved_nusd"] == 0


def test_migration_refuses_to_discard_receipts(database):
    engine, (a, _) = database
    store.reserve_tokens(a, CALL)
    with engine.begin() as conn:
        revision = migration("09b3b480de77_create_tenant_budgets", conn)
        with pytest.raises(DBAPIError, match="Export and remove budget receipts"), conn.begin_nested():
            revision.downgrade()
        conn.execute(text("DELETE FROM tenant_budget_reservation"))
        revision.downgrade()
        assert conn.scalar(text("SELECT to_regclass('tenant_budget_policy')")) is None
        assert conn.scalar(text("SELECT count(*) FROM tenant_quota_policy")) == 2


def test_policy_updates_affect_admission_and_tariff_updates_do_not_reprice_receipts(database):
    engine, (a, _) = database
    receipt = store.reserve_tokens(a, CALL)
    store.mark_dispatched(receipt)
    with engine.begin() as conn:
        conn.execute(text("UPDATE tenant_budget_policy SET monthly_limit_nusd = 90 WHERE tenant_id = :a"), {"a": a})
        conn.execute(text("UPDATE model_budget_price SET input_nusd_per_token = 20, output_nusd_per_token = 30"))
    with pytest.raises(ledger.BudgetExceeded):
        store.reserve_tokens(a, CALL)
    assert current(engine, a)["monthly_limit_nusd"] == 90
    assert store.settle_tokens(receipt, 2, ledger.CostEvidence(1, 1)) == "SETTLED"
    assert current(engine, a)["consumed_nusd"] == 15
