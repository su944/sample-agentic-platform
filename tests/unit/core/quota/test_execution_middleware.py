import asyncio
from uuid import UUID, uuid4

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse

from agentic_platform.core.context.request_context import get_tenant_context, tenant_context_var
from agentic_platform.core.middleware.auth import token_auth_converter
from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware
from agentic_platform.core.quota import store
from agentic_platform.core.quota.execution_middleware import ExecutionQuotaMiddleware
from agentic_platform.core.tenant import service
from agentic_platform.core.tenant.models import Tenant, TenantContext, TenantMembership, TenantRole, TenantStatus

TENANT = TenantContext(UUID(int=1), "caller", TenantRole.MEMBER)
PERMIT = store.Permit(TENANT.tenant_id, uuid4(), 60)


@pytest.fixture
def permits(monkeypatch):
    released = []

    def acquire(selected):
        assert selected == TENANT.tenant_id
        assert get_tenant_context() == TENANT
        return PERMIT

    monkeypatch.setattr(store, "acquire_execution", acquire)
    monkeypatch.setattr(store, "release_execution", released.append)
    return released


def authorized_app(monkeypatch, enabled=True):
    monkeypatch.setenv("TENANT_AUTH_ENABLED", "true" if enabled else "false")
    monkeypatch.setattr(token_auth_converter, "USER_CLIENT_ID", "user-app")
    monkeypatch.setattr(token_auth_converter, "M2M_CLIENT_ID", "service-app")
    monkeypatch.setattr(CognitoTokenVerifier, "validate_token", lambda _, token: {
        "client_id": "service-app" if token == "service" else "user-app", "sub": "caller",
    })
    monkeypatch.setattr(service, "get_membership", lambda tenant, user: TenantMembership(
        Tenant(tenant, "A", TenantStatus.ACTIVE), user, TenantRole.MEMBER, TenantStatus.ACTIVE
    ) if (tenant, user) == (TENANT.tenant_id, TENANT.user_id) else None)
    app = FastAPI()
    configuration_server_middleware(app, path_prefix="/api/chat", execution_paths=("/invoke",))

    @app.post("/invoke")
    async def invoke():
        return {"ok": True}

    @app.post("/internal-memory")
    async def internal_memory():
        return {"ok": True}

    return TestClient(app)


def test_verified_invocation_releases_once_and_internal_endpoint_is_not_charged(monkeypatch, permits):
    client = authorized_app(monkeypatch)
    headers = {"Authorization": "Bearer user", "X-Tenant-ID": str(TENANT.tenant_id)}
    assert client.post("/api/chat/invoke", headers=headers).status_code == 200
    assert client.post("/internal-memory", headers=headers).status_code == 200
    assert permits == [PERMIT]


def test_429_includes_retry_after_before_a_stream_can_start(monkeypatch):
    def exhausted(_):
        raise store.QuotaExceeded("concurrency", 7)

    monkeypatch.setattr(store, "acquire_execution", exhausted)
    client = authorized_app(monkeypatch)
    headers = {"Authorization": "Bearer user", "X-Tenant-ID": str(TENANT.tenant_id)}
    response = client.post("/invoke", headers=headers)
    assert (response.status_code, response.headers["Retry-After"]) == (429, "7")
    assert response.json()["detail"] == "Tenant concurrency quota exceeded"


def test_forged_tenant_and_service_cannot_admit(monkeypatch, permits):
    client = authorized_app(monkeypatch)
    assert client.post("/invoke", headers={
        "Authorization": "Bearer user", "X-Tenant-ID": str(UUID(int=2)),
    }).status_code == 403
    assert client.post("/invoke", headers={
        "Authorization": "Bearer service", "X-Tenant-ID": str(TENANT.tenant_id),
    }).status_code == 403
    assert not permits


def test_legacy_mode_does_not_admit_or_release(monkeypatch, permits):
    assert authorized_app(monkeypatch, enabled=False).post("/invoke").status_code == 200
    assert not permits


_SCOPE = {
    "type": "http", "method": "POST", "path": "/invoke", "asgi": {"spec_version": "2.3"},
}


async def unused(*args):
    raise AssertionError("Unexpected ASGI event")


@pytest.mark.asyncio
async def test_exception_releases(permits):
    async def app(*args):
        raise ValueError("execution failed")

    reset = tenant_context_var.set(TENANT)
    try:
        # AnyIO groups uncaught application exceptions on task-group exit.
        with pytest.raises(ExceptionGroup) as caught:
            await ExecutionQuotaMiddleware(app, ("/invoke",))(_SCOPE, unused, unused)
        assert isinstance(caught.value.exceptions[0], ValueError)
    finally:
        tenant_context_var.reset(reset)
    assert permits == [PERMIT]


@pytest.mark.asyncio
async def test_cancellation_releases(permits):
    entered = asyncio.Event()

    async def app(*args):
        entered.set()
        await anyio.sleep_forever()

    reset = tenant_context_var.set(TENANT)
    try:
        task = asyncio.create_task(ExecutionQuotaMiddleware(app, ("/invoke",))(_SCOPE, unused, unused))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        tenant_context_var.reset(reset)
    assert permits == [PERMIT]


@pytest.mark.asyncio
async def test_stream_holds_permit_and_releases_on_disconnect(permits):
    chunk = asyncio.Event()

    async def receive():
        await chunk.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            assert not permits
            chunk.set()

    async def events():
        assert get_tenant_context() == TENANT
        yield "chunk"
        await anyio.sleep_forever()

    reset = tenant_context_var.set(TENANT)
    try:
        await ExecutionQuotaMiddleware(StreamingResponse(events()), ("/invoke",))(_SCOPE, receive, send)
    finally:
        tenant_context_var.reset(reset)
    assert permits == [PERMIT]


@pytest.mark.asyncio
async def test_lost_lease_cancels_running_execution(permits, monkeypatch):
    permit = store.Permit(TENANT.tenant_id, uuid4(), 1)
    monkeypatch.setattr(store, "acquire_execution", lambda _: permit)
    monkeypatch.setattr(store, "renew_execution", lambda _: False)
    messages = []

    async def app(*args):
        await anyio.sleep_forever()

    async def send(message):
        messages.append(message)

    reset = tenant_context_var.set(TENANT)
    try:
        with anyio.fail_after(3):
            await ExecutionQuotaMiddleware(app, ("/invoke",))(_SCOPE, unused, send)
    finally:
        tenant_context_var.reset(reset)
    assert messages[0]["status"] == 503
    assert permits == [permit]
