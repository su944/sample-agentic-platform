from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from starlette.responses import StreamingResponse

from agentic_platform.core.context.request_context import get_auth_context, get_auth_token, get_tenant_context
from agentic_platform.core.middleware.auth import token_auth_converter
from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware
from agentic_platform.core.tenant import service
from agentic_platform.core.tenant.models import Tenant, TenantMembership, TenantRole, TenantStatus

TEAM_A = UUID("00000000-0000-4000-8000-000000000001")
TEAM_B = UUID("00000000-0000-4000-8000-000000000002")
USER = {"Authorization": "Bearer user-token"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("TENANT_AUTH_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "local")  # Tenant mode must still require a real identity.
    monkeypatch.setattr(token_auth_converter, "USER_CLIENT_ID", "user-app")
    monkeypatch.setattr(token_auth_converter, "M2M_CLIENT_ID", "service-app")

    def validate_token(self, token):
        assert self.require_access_token
        if token == "user-token":
            return {"client_id": "user-app", "sub": "user-a"}
        if token == "service-token":
            return {"client_id": "service-app"}
        return {"client_id": "unregistered-app"}

    monkeypatch.setattr(CognitoTokenVerifier, "validate_token", validate_token)

    def get_membership(tenant_id, user_id):
        if user_id != "user-a" or tenant_id not in (TEAM_A, TEAM_B):
            return None
        role = TenantRole.ADMIN if tenant_id == TEAM_A else TenantRole.MEMBER
        return TenantMembership(Tenant(tenant_id, str(tenant_id), TenantStatus.ACTIVE), user_id, role, TenantStatus.ACTIVE)

    monkeypatch.setattr(service, "get_membership", get_membership)
    app = FastAPI()
    configuration_server_middleware(app, path_prefix="/api/test")

    @app.post("/invocations")
    async def invoke():
        return get_tenant_context()

    @app.get("/stream")
    async def stream():
        async def events():
            yield str(get_tenant_context().tenant_id)
            yield ":" + get_auth_token()
        return StreamingResponse(events())

    @app.get("/health")
    async def health():
        return {"healthy": True, "tenant": get_tenant_context()}

    return TestClient(app)


def test_same_user_can_select_two_authorized_tenants(client):
    first = client.post("/api/test/invocations", headers={**USER, "X-Tenant-ID": str(TEAM_A)},
                        json={"tenant_id": str(TEAM_B), "user_id": "injected"})
    second = client.post("/invocations", headers={**USER, "X-Tenant-ID": str(TEAM_B)})
    assert first.json() == {"tenant_id": str(TEAM_A), "user_id": "user-a", "role": "admin"}
    assert second.json() == {"tenant_id": str(TEAM_B), "user_id": "user-a", "role": "member"}


@pytest.mark.parametrize(
    ("selection", "status"),
    [(None, 400), ("invalid", 400), ("00000000-0000-4000-8000-000000000003", 403)],
)
def test_selection_rejected(client, selection, status):
    headers = USER if selection is None else {**USER, "X-Tenant-ID": selection}
    assert client.post("/invocations", headers=headers).status_code == status


def test_duplicate_header_rejected(client):
    headers = [*USER.items(), ("X-Tenant-ID", str(TEAM_A)), ("X-Tenant-ID", str(TEAM_B))]
    assert client.post("/invocations", headers=headers).status_code == 400


@pytest.mark.parametrize(("tenant_status", "membership_status"), [
    (TenantStatus.SUSPENDED, TenantStatus.ACTIVE),
    (TenantStatus.ACTIVE, TenantStatus.SUSPENDED),
])
def test_suspended_tenant_or_membership(client, monkeypatch, tenant_status, membership_status):
    membership = TenantMembership(Tenant(TEAM_A, "A", tenant_status), "user-a", TenantRole.MEMBER, membership_status)
    monkeypatch.setattr(service, "get_membership", lambda *_: membership)
    assert client.post("/invocations", headers={**USER, "X-Tenant-ID": str(TEAM_A)}).status_code == 403


@pytest.mark.parametrize(("token", "status"), [(None, 401), ("service-token", 403), ("unknown-token", 401)])
def test_unverified_or_non_user_identity(client, token, status):
    headers = {"X-Tenant-ID": str(TEAM_A)}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    assert client.post("/invocations", headers=headers).status_code == status


def test_database_error_fails_closed(client, monkeypatch):
    def unavailable(*args):
        raise OperationalError(None, None, RuntimeError("private connection details"))

    monkeypatch.setattr(service, "get_membership", unavailable)
    response = client.post("/invocations", headers={**USER, "X-Tenant-ID": str(TEAM_A)})
    assert response.status_code == 503
    assert response.json() == {"detail": "Tenant authorization unavailable"}


def test_stream_context_and_public_health(client):
    response = client.get("/stream", headers={**USER, "X-Tenant-ID": str(TEAM_A)})
    assert response.text == f"{TEAM_A}:user-token"
    assert client.get("/health").json() == {"healthy": True, "tenant": None}
    assert get_tenant_context() is get_auth_context() is get_auth_token() is None


@pytest.mark.asyncio
async def test_context_is_restored_after_application_error():
    from agentic_platform.core.middleware.request_context_middleware import RequestContextMiddleware
    from agentic_platform.core.models.auth_models import AgenticPlatformAuth, UserAuth

    auth = AgenticPlatformAuth.from_user(UserAuth(user_id="test"))
    scope = {
        "type": "http", "method": "GET", "path": "/", "headers": [(b"authorization", b"Bearer transient")],
        "state": {"auth": auth},
    }

    async def failing_app(scope, receive, send):
        assert get_auth_context() is auth
        assert get_auth_token() == "transient"
        raise RuntimeError("test failure")

    async def unused(*args):
        raise AssertionError("unexpected ASGI call")

    with pytest.raises(RuntimeError, match="test failure"):
        await RequestContextMiddleware(failing_app)(scope, unused, unused)
    assert get_tenant_context() is get_auth_context() is get_auth_token() is None


def test_tenant_verifier_requires_cognito_issuer_and_access_token(monkeypatch):
    from time import time
    from types import SimpleNamespace

    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from fastapi import HTTPException

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    verifier = CognitoTokenVerifier(require_access_token=True)
    monkeypatch.setattr(verifier, "issuer_configured", True)
    monkeypatch.setattr(verifier.jwks_client, "get_signing_key_from_jwt", lambda _: SimpleNamespace(key=key.public_key()))

    claims = {"sub": "user-a", "client_id": "user-app", "iss": verifier.issuer,
              "token_use": "access", "exp": int(time()) + 60}
    assert verifier.validate_token(jwt.encode(claims, key, algorithm="RS256"))["sub"] == "user-a"
    for invalid_claim in ({"iss": "https://wrong.example"}, {"token_use": "id"}, {"client_id": None}):
        invalid = {**claims, **invalid_claim}
        with pytest.raises(HTTPException) as rejection:
            verifier.validate_token(jwt.encode(invalid, key, algorithm="RS256"))
        assert rejection.value.status_code == 401
