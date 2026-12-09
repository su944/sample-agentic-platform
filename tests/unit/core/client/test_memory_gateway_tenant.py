from uuid import UUID

import pytest
import requests

from agentic_platform.core.client.memory_gateway import memory_gateway_client
from agentic_platform.core.context.request_context import auth_token_var, tenant_context_var
from agentic_platform.core.models.memory_models import GetSessionContextRequest
from agentic_platform.core.tenant.models import TenantContext, TenantRole

TENANT = TenantContext(UUID(int=1), "user", TenantRole.MEMBER)


@pytest.fixture
def scoped_token():
    auth = auth_token_var.set("original-user-token")
    tenant = tenant_context_var.set(TENANT)
    try:
        yield
    finally:
        tenant_context_var.reset(tenant)
        auth_token_var.reset(auth)


def test_forwards_verified_selection_and_original_caller_without_redirects(monkeypatch, scoped_token):
    monkeypatch.setattr(memory_gateway_client, "MEMORY_GATEWAY_URL", "https://memory.example")
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": []}

    def post(url, **options):
        calls.append((url, options))
        return Response()

    monkeypatch.setattr(requests, "post", post)
    memory_gateway_client.MemoryGatewayClient.get_session_context(
        GetSessionContextRequest(user_id="untrusted-body-user", tenant_id="untrusted-body-tenant")
    )
    assert len(calls) == 1
    url, options = calls[0]
    assert url == "https://memory.example/get-session-context"
    assert options["headers"] == {"X-Tenant-ID": str(TENANT.tenant_id), "Authorization": "Bearer original-user-token"}
    assert "tenant_id" not in options["json"]
    assert options["allow_redirects"] is False


def test_tenant_gateway_requires_https(monkeypatch, scoped_token):
    monkeypatch.setattr(memory_gateway_client, "MEMORY_GATEWAY_URL", "http://memory.example")
    with pytest.raises(requests.RequestException, match="HTTPS"):
        memory_gateway_client.MemoryGatewayClient._get_auth_headers()


def test_gateway_rechecks_propagated_membership_and_rejects_forged_selection(monkeypatch, scoped_token):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agentic_platform.core.context.request_context import get_tenant_context
    from agentic_platform.core.middleware.auth import token_auth_converter
    from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
    from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware
    from agentic_platform.core.tenant import service
    from agentic_platform.core.tenant.models import Tenant, TenantMembership, TenantStatus
    from agentic_platform.service.memory_gateway.api.get_session_controller import GetSessionContextController
    from agentic_platform.service.memory_gateway.client.memory.memory_client import MemoryClient
    from agentic_platform.core.models.memory_models import GetSessionContextResponse

    monkeypatch.setattr(memory_gateway_client, "MEMORY_GATEWAY_URL", "https://memory.example")
    monkeypatch.setenv("TENANT_AUTH_ENABLED", "true")
    monkeypatch.setattr(token_auth_converter, "USER_CLIENT_ID", "agents")
    monkeypatch.setattr(token_auth_converter, "M2M_CLIENT_ID", "service")
    monkeypatch.setattr(
        CognitoTokenVerifier,
        "validate_token",
        lambda self, token: {"client_id": "service" if token == "service-token" else "agents", "sub": "user"},
    )
    membership = TenantMembership(
        Tenant(TENANT.tenant_id, "A", TenantStatus.ACTIVE), "user", TENANT.role, TenantStatus.ACTIVE
    )
    monkeypatch.setattr(service, "get_membership",
                        lambda tenant_id, user_id: membership if (tenant_id, user_id) == (TENANT.tenant_id, "user") else None)
    seen = []

    def read(request):
        seen.append((request.user_id, get_tenant_context().tenant_id))
        return GetSessionContextResponse(results=[])

    monkeypatch.setattr(MemoryClient, "get_session_context", read)
    app = FastAPI()
    configuration_server_middleware(app, path_prefix="/api/memory")

    @app.post("/get-session-context")
    def get_session(request: GetSessionContextRequest):
        return GetSessionContextController.get_session_context(request)

    client = TestClient(app)
    headers = memory_gateway_client.MemoryGatewayClient._get_auth_headers()
    assert client.post("/get-session-context", headers=headers, json={"user_id": "spoofed"}).status_code == 200
    forged = {**headers, "X-Tenant-ID": str(UUID(int=2))}
    assert client.post("/get-session-context", headers=forged, json={}).status_code == 403
    service_headers = {**headers, "Authorization": "Bearer service-token"}
    assert client.post("/get-session-context", headers=service_headers, json={}).status_code == 403
    from dataclasses import replace

    monkeypatch.setattr(service, "get_membership",
                        lambda *args: replace(membership, status=TenantStatus.SUSPENDED))
    assert client.post("/get-session-context", headers=headers, json={}).status_code == 403
    assert seen == [("user", TENANT.tenant_id)]


def test_legacy_gateway_refuses_tenant_header_instead_of_downgrading(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware

    monkeypatch.setenv("TENANT_AUTH_ENABLED", "false")
    app = FastAPI()
    configuration_server_middleware(app, path_prefix="/api/memory")

    @app.get("/data")
    def data():
        return {"legacy": True}

    client = TestClient(app)
    assert client.get("/data").status_code == 200
    assert client.get("/data", headers={"X-Tenant-ID": str(TENANT.tenant_id)}).status_code == 403
