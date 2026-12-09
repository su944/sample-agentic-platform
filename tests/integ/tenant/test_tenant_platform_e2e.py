"""Mock the provider and JWT signatures, while using real HTTP handlers and PostgreSQL."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from uuid import uuid4

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from agentic_platform.agent.agentic_chat.controller import agentic_chat_controller as chat_controller
from agentic_platform.agent.agentic_chat.server import app as chat_app
from agentic_platform.core.budget import ledger
from agentic_platform.core.client.llm_gateway import litellm_gateway_client as llm
from agentic_platform.core.client.memory_gateway import memory_gateway_client
from agentic_platform.core.context.request_context import get_tenant_context
from agentic_platform.core.db import postgres
from agentic_platform.core.middleware.auth import token_auth_converter
from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware
from agentic_platform.core.models.api_models import AgenticResponse
from agentic_platform.core.models.auth_models import AgenticPlatformAuth, UserAuth
from agentic_platform.core.models.llm_models import LLMRequest
from agentic_platform.core.models.memory_models import Message
from agentic_platform.core.models.streaming_models import DoneEvent, TextDeltaEvent
from agentic_platform.core.quota import store
from agentic_platform.core.tenant.service import authorize_tenant
from agentic_platform.service.memory_gateway.client.memory import pg_memory_client as pg
from agentic_platform.service.memory_gateway.prompt.create_memory_prompt import CreateMemoryPrompt
from agentic_platform.service.memory_gateway.server import app as memory_app
from test_memory_tenant_scope import database, migration  # noqa: F401  # pytest fixture

MODEL = "e2e-chat"
CALL = ledger.ModelCall("litellm", MODEL)


def provision(conn, tenant, user):
    conn.execute(text("""
        INSERT INTO tenant_membership (tenant_id, user_id, role) VALUES (:tenant, :user, 'admin')
    """), {"tenant": tenant, "user": user})
    conn.execute(text("""
        INSERT INTO tenant_quota_policy (
            tenant_id, request_limit, request_window_seconds,
            concurrency_limit, token_limit, token_window_seconds, tokens_per_call
        ) VALUES (:tenant, 10000, 3600, 32, 1000000, 3600, 10)
    """), {"tenant": tenant})
    conn.execute(text("INSERT INTO tenant_budget_policy VALUES (:tenant, 1000000000, 'USD', 80)"),
                 {"tenant": tenant})


@pytest.fixture
def platform(database, monkeypatch):  # noqa: F811  # injected fixture
    engine, admin, schema, tenants, _, _ = database
    with engine.connect() as conn:
        role = conn.scalar(text("SELECT current_user"))
    with admin.begin() as conn:
        conn.exec_driver_sql(f"SET LOCAL search_path = {schema}, public")
        for name in ("961af5e6b784_create_tenant_quotas", "09b3b480de77_create_tenant_budgets"):
            migration(name, conn).upgrade()
        for tenant, user in zip(tenants, ("alice", "bob"), strict=True):
            provision(conn, tenant, user)
        for model, operation in (
            (MODEL, "chat"),
            (CreateMemoryPrompt.model_fields["model_id"].default, "chat"),
            (pg.EMBEDDING_MODEL, "embedding"),
        ):
            conn.execute(text("""
                INSERT INTO model_budget_price (
                    provider, model, operation, input_nusd_per_token, output_nusd_per_token, token_ceiling
                ) VALUES ('litellm', :model, :operation, 5, 10, 10)
                ON CONFLICT DO NOTHING
            """), {"model": model, "operation": operation})
        conn.exec_driver_sql(f'GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {schema} TO "{role}"')

    monkeypatch.setattr(postgres, "write_postgres_db", engine)
    monkeypatch.setattr(store, "writer", lambda: engine)
    return engine, admin, schema, tenants


def secured(source, prefix, paths=()):
    app = FastAPI()
    app.include_router(source.router)
    for exception, handler in source.exception_handlers.items():
        app.add_exception_handler(exception, handler)
    configuration_server_middleware(app, path_prefix=prefix, execution_paths=paths)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def clients(platform, monkeypatch):
    _, _, _, (a, b) = platform
    monkeypatch.setenv("TENANT_AUTH_ENABLED", "true")
    monkeypatch.setenv("CHAT_PERSIST_HISTORY", "true")
    monkeypatch.setenv("MEMORY_PROVIDER", "postgres")
    monkeypatch.setattr(token_auth_converter, "USER_CLIENT_ID", "test-app")
    monkeypatch.setattr(token_auth_converter, "M2M_CLIENT_ID", "test-service-app")
    monkeypatch.setattr(CognitoTokenVerifier, "validate_token", lambda self, token: {
        "client_id": "test-service-app" if token == "service" else "test-app", "sub": token,
    })
    monkeypatch.setattr(memory_gateway_client, "MEMORY_GATEWAY_URL", "https://memory.test")
    memory = secured(memory_app, "/api/memory")
    chat = secured(chat_app, "/api/chat", ("/invoke", "/invocations", "/stream"))
    model_client = llm.LiteLLMGatewayClient(api_key="non-secret-test-token")
    model_client.api_endpoint = "http://mock-model.test"
    # Re-enable the actual metered clients for memory summarization/embedding.
    monkeypatch.setattr(pg.LLMGatewayClient, "chat_invoke", staticmethod(model_client.chat_invoke))
    monkeypatch.setattr(pg.LLMGatewayClient, "embed_invoke", staticmethod(model_client.embed_invoke))
    provider_calls = []

    class MockAgent:
        def __init__(self, history=()):
            self.history = list(history)

        def invoke(self, request):
            result = model_client.chat_invoke(LLMRequest(
                system_prompt="", messages=[*self.history, request.message], model_id=MODEL, hyperparams={},
            ))
            return AgenticResponse(session_id=request.session_id, message=Message.from_text("assistant", result.text))

        async def invoke_stream(self, request):
            from starlette.concurrency import run_in_threadpool
            reply = await run_in_threadpool(self.invoke, request)
            yield TextDeltaEvent(session_id=request.session_id, text=reply.text)
            yield DoneEvent(session_id=request.session_id)

    monkeypatch.setattr(chat_controller, "StrandsAgenticChatAgent", MockAgent)

    def post(url, **kwargs):
        response = requests.Response()
        response.url = url
        payload = kwargs["json"]
        if url.startswith("https://memory.test/"):
            assert kwargs["allow_redirects"] is False
            local = memory.post(url.removeprefix("https://memory.test"), json=payload, headers=kwargs["headers"])
            response.status_code = local.status_code
            response._content = local.content
            return response

        assert url.startswith("http://mock-model.test/")
        tenant = get_tenant_context()
        assert tenant is not None
        provider_calls.append((tenant.tenant_id, payload["model"]))
        response.status_code = 200
        if url.endswith("/embeddings"):
            body = {"data": [{"embedding": [0.1] * 1024}], "usage": {"total_tokens": 2}}
        else:
            contents = [str(item.get("content")) for item in payload["messages"]]
            if any("simulate-timeout" in item for item in contents):
                raise requests.Timeout("mock upstream timeout")
            if any("simulate-rate-limit" in item for item in contents):
                response.status_code = 429
                body = {"error": "mock upstream throttle"}
            else:
                message = "|".join(contents) if payload["model"] == MODEL else "<memory>fake summary</memory>"
                body = {
                    "id": f"test-{uuid4()}",
                    "choices": [{"message": {"content": message}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                }
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    headers = (
        {"Authorization": "Bearer alice", "X-Tenant-ID": str(a)},
        {"Authorization": "Bearer bob", "X-Tenant-ID": str(b)},
    )
    return chat, memory, headers, provider_calls


def prompt(session, message):
    return {"session_id": session, "message": {"role": "user", "text": message}}


def test_two_tenant_execution_memory_quota_and_budget(platform, clients):
    engine, _, _, (tenant_a, tenant_b) = platform
    chat, memory, (a, b), provider_calls = clients
    session = str(uuid4())
    first = chat.post("/invoke", headers=a, json=prompt(session, "only-alice"))
    assert first.status_code == 200, first.text
    assert chat.post("/invoke", headers=b, json=prompt(session, "only-bob")).status_code == 200
    stream = chat.post("/stream", headers=a, json=prompt(session, "alice-followup"))
    assert stream.status_code == 200
    assert "only-alice" in stream.text and "only-bob" not in stream.text
    assert "event: done" in stream.text
    assert provider_calls[-1][0] == tenant_a

    a_memory = memory.post("/create-memory", headers=a, json={
        "session_id": session, "user_id": "bob", "agent_id": "agent",
        "session_context": {"session_id": session, "messages": [{"role": "user", "text": "private-memory"}]},
    })
    assert a_memory.status_code == 200, a_memory.text
    memory_id = a_memory.json()["memory"]["memory_id"]
    read = memory.post("/get-memories", headers=b, json={"session_id": session, "user_id": "alice"})
    assert read.json()["memories"] == []
    assert memory.post("/delete-memory", headers=b, json={"session_id": session, "memory_id": memory_id}).status_code == 404
    forged = {**a, "X-Tenant-ID": str(tenant_b)}
    assert memory.post("/get-session-context", headers=forged, json={"session_id": session}).status_code == 403
    read_a = memory.post("/get-session-context", headers=a, json={"session_id": session})
    assert "only-alice" in read_a.text and "only-bob" not in read_a.text
    assert memory.get("/tenant-budget", headers=forged).status_code == 403

    # Charge each agent invocation only once, despite inter-service reads,
    # writes, and model calls during the same execution.
    with engine.begin() as conn:
        requests_a = conn.scalar(text("""
            SELECT sum(amount) FROM tenant_quota_window WHERE tenant_id = :tenant AND kind = 'request'
        """), {"tenant": tenant_a})
        assert requests_a == 2
        conn.execute(text("UPDATE tenant_quota_policy SET request_limit = 2 WHERE tenant_id = :tenant"),
                     {"tenant": tenant_a})
    assert chat.post("/invoke", headers=a, json=prompt(session, "rate-denied")).status_code == 429
    assert chat.post("/invoke", headers=b, json=prompt(session, "not-blocked")).status_code == 200
    with engine.begin() as conn:
        conn.execute(text("UPDATE tenant_quota_policy SET request_limit = 100 WHERE tenant_id = :tenant"),
                     {"tenant": tenant_a})
        conn.execute(text("UPDATE tenant_budget_policy SET monthly_limit_nusd = 0 WHERE tenant_id = :tenant"),
                     {"tenant": tenant_a})
    calls_before = len(provider_calls)
    assert chat.post("/invoke", headers=a, json=prompt(session, "budget-denied")).status_code == 429
    assert len(provider_calls) == calls_before
    assert chat.post("/invoke", headers=b, json=prompt(session, "still-not-blocked")).status_code == 200
    assert memory.get("/tenant-budget", headers=a).json()["rejections"] == 1
    assert memory.get("/tenant-budget", headers=b).json()["rejections"] == 0


@pytest.mark.parametrize("upstream_failure", ["simulate-timeout", "simulate-rate-limit"])
def test_failed_model_keeps_unknown_cost_and_returns_execution_permit(platform, clients, upstream_failure):
    engine, _, _, (tenant_a, _) = platform
    chat, memory, (a, _), _ = clients
    assert chat.post("/invoke", headers=a, json=prompt(str(uuid4()), upstream_failure)).status_code == 500
    status = memory.get("/tenant-budget", headers=a).json()
    assert status["reserved_nusd"] == "100"
    assert status["outstanding_reservations"] == 1
    assert status["reconciliation_failures"] == 1
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT count(*) FROM tenant_execution_lease WHERE tenant_id = :tenant"),
                           {"tenant": tenant_a}) == 0


def test_accounting_database_failure_never_dispatches(clients, monkeypatch):
    from sqlalchemy.exc import OperationalError

    chat, _, (a, _), calls = clients
    def failed(tenant, call):
        raise OperationalError("unavailable", {}, RuntimeError("test"))

    monkeypatch.setattr(store, "reserve_tokens", failed)
    result = chat.post("/invoke", headers=a, json=prompt(str(uuid4()), "no upstream"))
    assert result.status_code == 503
    assert not calls


def test_local_database_admission_benchmark(platform):
    if os.getenv("P1_BENCHMARK") != "1":
        pytest.skip("Set P1_BENCHMARK=1 for the optional database-only load sample")
    engine, _, _, tenants = platform
    cohort = [(tenants[0], "alice"), (tenants[1], "bob")]
    with engine.begin() as conn:
        for index in range(8):
            tenant, user = uuid4(), f"benchmark-{index}"
            conn.execute(text("INSERT INTO tenant (id, name) VALUES (:id, 'Benchmark')"), {"id": tenant})
            provision(conn, tenant, user)
            cohort.append((tenant, user))

    def cycle(pair):
        started = perf_counter()
        tenant, user = pair
        context = authorize_tenant(AgenticPlatformAuth.from_user(UserAuth(user_id=user)), [str(tenant)])
        permit = store.acquire_execution(context.tenant_id)
        try:
            reservation = store.reserve_tokens(context.tenant_id, CALL)
            store.mark_dispatched(reservation)
            store.settle_tokens(reservation, 4, ledger.CostEvidence(3, 1))
        finally:
            store.release_execution(permit)
        return (perf_counter() - started) * 1000

    for count, teams in [(20, 1), (100, 1), (1000, 1), (1000, 10)]:
        started = perf_counter()
        with ThreadPoolExecutor(8) as pool:
            durations = sorted(pool.map(cycle, (cohort[i % teams] for i in range(count))))
        elapsed = perf_counter() - started
        if count > 20:
            print(f"P1_METRICS operations={count} tenants={teams} workers=8 "
                  f"throughput={count / elapsed:.2f}/s p50={durations[count // 2]:.2f}ms "
                  f"p95={durations[int(count * 0.95) - 1]:.2f}ms")
