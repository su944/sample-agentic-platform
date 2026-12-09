"""Exercise tenant memory queries and RLS against disposable PostgreSQL."""

import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from agentic_platform.core.context.request_context import tenant_context_var
from agentic_platform.core.models.memory_models import (
    CreateMemoryRequest,
    DeleteMemoryRequest,
    GetMemoriesRequest,
    GetSessionContextRequest,
    Message,
    SessionContext,
    UpsertSessionContextRequest,
)
from agentic_platform.core.tenant.models import TenantContext, TenantRole
from agentic_platform.service.memory_gateway.client.memory import pg_memory_client as pg
from agentic_platform.service.memory_gateway.client.memory.errors import SessionRevisionConflict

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
    schema = f"test_memory_{uuid4().hex[:10]}"
    role = f"test_actor_{uuid4().hex[:10]}"
    app = None
    try:
        with admin.begin() as conn:
            conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
            conn.exec_driver_sql(f"SET LOCAL search_path = {schema}, public")
            conn.exec_driver_sql(f"CREATE ROLE {role} NOSUPERUSER NOBYPASSRLS")
            base = migration("ceb61c324258_create_memory_tables", conn)
            vector = conn.scalar(text("SELECT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector')"))
            if not vector:
                # Embedded PostgreSQL may lack pgvector. Exercise the real SQL
                # migration, queries and RLS using text-backed embeddings, and
                # run cosine search only when pgvector is actually available.
                execute = base.op.execute

                def execute_without_vector(sql):
                    if "CREATE EXTENSION IF NOT EXISTS vector;" not in sql:
                        execute(sql.replace("vector(1024)", "TEXT"))

                monkeypatch.setattr(base.op, "execute", execute_without_vector)
            base.upgrade()
            migration("51b90f0ba646_create_tenant_memberships", conn).upgrade()
            legacy_id = str(uuid4())
            conn.execute(text("""
                INSERT INTO session_context (session_id, user_id, messages)
                VALUES (:id, 'same-user', '[]')
            """), {"id": legacy_id})
            migration("73e5cd05b219_scope_memory_to_tenant", conn).upgrade()
            conn.exec_driver_sql(f"GRANT USAGE ON SCHEMA {schema} TO {role}")
            conn.exec_driver_sql(f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {schema} TO {role}")
            conn.exec_driver_sql(f"GRANT USAGE ON ALL SEQUENCES IN SCHEMA {schema} TO {role}")
            tenants = (uuid4(), uuid4())
            for tenant_id in tenants:
                conn.execute(text("INSERT INTO tenant (id, name) VALUES (:id, 'test')"), {"id": tenant_id})

        app = create_engine(url, connect_args={"options": f"-c role={role} -c search_path={schema},public"})
        monkeypatch.setattr(pg, "write_db", app)
        monkeypatch.setattr(pg, "read_db", app)
        monkeypatch.setattr(pg.LLMGatewayClient, "chat_invoke", lambda _: SimpleNamespace(text="<memory>text</memory>"))
        monkeypatch.setattr(pg.LLMGatewayClient, "embed_invoke", lambda _: SimpleNamespace(embedding=[0.1] * 1024))
        yield app, admin, schema, tenants, legacy_id, vector
    finally:
        if app is not None:
            app.dispose()
        with admin.begin() as conn:
            conn.exec_driver_sql(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            conn.exec_driver_sql(f"DROP ROLE IF EXISTS {role}")
        admin.dispose()


@contextmanager
def as_tenant(tenant_id, user_id="same-user"):
    reset = tenant_context_var.set(TenantContext(tenant_id, user_id, TenantRole.MEMBER))
    try:
        yield
    finally:
        tenant_context_var.reset(reset)


def upsert(session_id, content, expected_revision=None):
    context = SessionContext(session_id=session_id, user_id="same-user", messages=[Message.from_text("user", content)])
    return pg.PGMemoryClient.upsert_session_context(
        UpsertSessionContextRequest(session_context=context, expected_revision=expected_revision)
    ).session_context


def create_memory(session_id, content):
    return pg.PGMemoryClient.create_memory(CreateMemoryRequest(
        session_id=session_id,
        user_id="spoofed",
        agent_id=str(uuid4()),
        session_context=SessionContext(session_id=session_id, messages=[Message.from_text("user", content)]),
    )).memory


def test_partition_rls_concurrency_and_rollback(database):
    app, admin, schema, (tenant_a, tenant_b), legacy_id, vector = database
    session_id = str(uuid4())
    read_session = GetSessionContextRequest(user_id="same-user", session_id=session_id, require_revision=True)
    read_legacy = GetSessionContextRequest(user_id="same-user", session_id=legacy_id)
    read_memory = GetMemoriesRequest(session_id=session_id)
    with as_tenant(tenant_a):
        assert not pg.PGMemoryClient.get_session_context(read_legacy).results
        assert upsert(session_id, "alpha", 0).revision == 1
        a_memory = create_memory(session_id, "alpha memory")
    with as_tenant(tenant_b):
        assert not pg.PGMemoryClient.get_session_context(read_session).results
        assert not pg.PGMemoryClient.get_memories(read_memory).memories
        assert upsert(session_id, "beta", 0).revision == 1
        b_memory = create_memory(session_id, "beta memory")
        delete_a = DeleteMemoryRequest(session_id=session_id, memory_id=a_memory.memory_id)
        assert not pg.PGMemoryClient.delete_memory(delete_a, "same-user").deleted
        assert pg.PGMemoryClient.get_session_context(read_session).results[0].messages[0].text == "beta"
        # Both tenants use the same public session ID and Cognito user ID.
        assert "beta memory" in pg.PGMemoryClient.get_memories(read_memory).memories[0].content
        with app.begin() as conn:
            pg._set_memory_scope(conn, tenant_context_var.get())
            assert conn.scalar(text("SELECT count(*) FROM memory")) == 1
            with pytest.raises(DBAPIError), conn.begin_nested():
                conn.execute(text("""
                    INSERT INTO session_context (tenant_id, user_id, session_id, messages)
                    VALUES (:tenant, 'same-user', :session, '[]')
                """), {"tenant": tenant_a, "session": str(uuid4())})
            with pytest.raises(DBAPIError), conn.begin_nested():
                conn.execute(text("UPDATE memory SET tenant_id = :tenant"), {"tenant": tenant_a})

    # Query with no application predicates and no transaction scope.
    with app.connect() as conn:
        assert conn.scalar(text("SELECT count(*) FROM memory")) == 0
    with as_tenant(tenant_a, "other-user"):
        assert not pg.PGMemoryClient.get_session_context(read_session).results
        with pytest.raises(PermissionError):
            upsert(session_id, "forged")
        assert not pg.PGMemoryClient.delete_memory(delete_a, "spoofed").deleted
    with as_tenant(tenant_a):
        assert pg.PGMemoryClient.get_session_context(read_session).results[0].messages[0].text == "alpha"
        query = read_memory.model_copy(update={"embedding": [0.1] * 1024}) if vector else read_memory
        assert "alpha memory" in pg.PGMemoryClient.get_memories(query).memories[0].content

    def compare_and_swap(text_value):
        with as_tenant(tenant_a):
            try:
                return upsert(session_id, text_value, 1).revision
            except SessionRevisionConflict:
                return 0

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(compare_and_swap, ["one", "two"])) == [0, 2]
    assert not pg.PGMemoryClient.get_session_context(read_session).results
    assert pg.PGMemoryClient.get_session_context(read_legacy).results[0].session_id == legacy_id
    assert not pg.PGMemoryClient.delete_memory(delete_a, "same-user").deleted
    with as_tenant(tenant_a):
        assert not pg.PGMemoryClient.delete_memory(
            DeleteMemoryRequest(session_id=session_id, memory_id=b_memory.memory_id), "same-user"
        ).deleted
        assert pg.PGMemoryClient.delete_memory(delete_a, "same-user").deleted
        assert not pg.PGMemoryClient.get_memories(read_memory).memories
    with as_tenant(tenant_b):
        assert pg.PGMemoryClient.get_memories(read_memory).memories[0].memory_id == b_memory.memory_id

    with admin.begin() as conn:
        conn.exec_driver_sql(f"SET LOCAL search_path = {schema}, public")
        revision = migration("73e5cd05b219_scope_memory_to_tenant", conn)
        with pytest.raises(DBAPIError, match="Export and remove tenant memory"), conn.begin_nested():
            revision.downgrade()
        conn.execute(text("DELETE FROM memory WHERE tenant_id IS NOT NULL"))
        conn.execute(text("DELETE FROM session_context WHERE tenant_id IS NOT NULL"))
        revision.downgrade()
        assert str(conn.scalar(text("SELECT session_id FROM session_context"))) == legacy_id
