from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from agentic_platform.core.budget import api, ledger
from agentic_platform.core.client.llm_gateway import litellm_gateway_client as llm
from agentic_platform.core.context.request_context import tenant_context_var
from agentic_platform.core.middleware.auth import token_auth_converter
from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware
from agentic_platform.core.models.embedding_models import EmbedRequest
from agentic_platform.core.models.llm_models import LLMRequest
from agentic_platform.core.quota import store
from agentic_platform.core.quota.model_usage import ModelUsage
from agentic_platform.core.tenant import service
from agentic_platform.core.tenant.models import Tenant, TenantContext, TenantMembership, TenantRole, TenantStatus

TENANT = TenantContext(UUID(int=3), "user", TenantRole.ADMIN)
EMBED = EmbedRequest(model_id="amazon.titan-embed-text-v2:0", text="input")
CHAT = LLMRequest(system_prompt="", messages=[], model_id="test", hyperparams={})


@pytest.fixture
def billing(monkeypatch):
    receipt = store.Reservation(TENANT.tenant_id, uuid4(), billable=True)
    log = []

    def reserve(tenant, call):
        assert tenant == TENANT.tenant_id
        log.append(("reserve", call))
        return receipt

    def dispatch(record):
        log.append(("dispatch", record))

    def settle(record, tokens, evidence):
        log.append(("settle", record, tokens, evidence))

    monkeypatch.setattr(store, "reserve_tokens", reserve)
    monkeypatch.setattr(store, "mark_dispatched", dispatch)
    monkeypatch.setattr(store, "settle_tokens", settle)
    reset = tenant_context_var.set(TENANT)
    try:
        yield log
    finally:
        tenant_context_var.reset(reset)


def test_reported_usage_and_cost_are_routed_to_same_receipt(monkeypatch, billing):
    class Response:
        status_code = 200
        headers = {"x-litellm-response-cost": "0.0000001371", "x-request-id": "upstream-id"}

        def json(self):
            return {"data": [{"embedding": [0.01]}], "usage": {"total_tokens": 8}}

    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: Response())
    assert llm.LiteLLMGatewayClient(api_key="test").embed_invoke(EMBED).embedding == [0.01]
    assert [item[0] for item in billing] == ["reserve", "dispatch", "settle"]
    assert billing[0][1] == ledger.ModelCall("litellm", EMBED.model_id, "embedding")
    assert billing[-1][2:] == (8, ledger.CostEvidence(8, 0, 138, "upstream-id"))


def test_budget_rejection_never_dispatches(monkeypatch, billing):
    def reject(*args):
        raise ledger.BudgetExceeded(120)

    def upstream(*args, **kwargs):
        pytest.fail("Request reached provider after budget rejection")

    monkeypatch.setattr(store, "reserve_tokens", reject)
    monkeypatch.setattr(llm.requests, "post", upstream)
    with pytest.raises(ledger.BudgetExceeded) as rejected:
        llm.LiteLLMGatewayClient(api_key="test").embed_invoke(EMBED)
    assert rejected.value.headers == {"Retry-After": "120"}
    assert not billing


def test_dispatch_marker_failure_never_sends(monkeypatch, billing):
    def fail(_):
        raise ledger.BudgetUnavailable()

    def upstream(*args, **kwargs):
        pytest.fail("Request reached provider without a durable dispatch marker")

    monkeypatch.setattr(store, "mark_dispatched", fail)
    monkeypatch.setattr(llm.requests, "post", upstream)
    with pytest.raises(ledger.BudgetUnavailable):
        llm.LiteLLMGatewayClient(api_key="test").embed_invoke(EMBED)
    assert [event[0] for event in billing] == ["reserve"]


def test_model_failure_after_dispatch_leaves_unresolved_charge(monkeypatch, billing):
    def fail(*args, **kwargs):
        raise TimeoutError("upstream")

    monkeypatch.setattr(llm.requests, "post", fail)
    with pytest.raises(TimeoutError):
        llm.LiteLLMGatewayClient(api_key="test").embed_invoke(EMBED)
    assert billing[-1][2:] == (None, ledger.CostEvidence())


@pytest.mark.parametrize("close_early", [False, True])
def test_interrupted_stream_does_not_refund_partial_usage(monkeypatch, billing, close_early):
    class Response:
        status_code = 200
        headers = {"x-litellm-call-id": "proxy-id"}

        def iter_lines(self, **kwargs):
            yield 'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":1,"total_tokens":8}}'

        def close(self):
            pass

    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: Response())
    stream = llm.LiteLLMGatewayClient(api_key="test").chat_invoke_stream(CHAT)
    if close_early:
        next(stream)
        stream.close()
    else:
        list(stream)  # EOF without the protocol completion marker.
    assert billing[-1][2:] == (None, ledger.CostEvidence(provider_request_id="proxy-id"))


def test_legacy_does_not_use_database(monkeypatch):
    def unexpected(*args):
        pytest.fail("Legacy invocation accessed tenant budget")

    class Response:
        status_code = 200

        def json(self):
            return {"data": [{"embedding": [0.01]}]}

    monkeypatch.setattr(store, "reserve_tokens", unexpected)
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: Response())
    assert llm.LiteLLMGatewayClient(api_key="test").embed_invoke(EMBED).embedding == [0.01]


def test_cost_parser_ignores_placeholders_and_uses_exact_arithmetic():
    usage = ModelUsage()
    for invalid in ("0", "-1", "NaN", "Infinity", "1e50"):
        usage.observe_response_cost(invalid)
        assert usage.response_cost_nusd is None
    usage.observe_response_cost("0.0000000011")
    assert usage.response_cost_nusd == 2


def test_financial_status_requires_authorized_tenant_and_admin(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setenv("TENANT_AUTH_ENABLED", "true")
    monkeypatch.setattr(token_auth_converter, "USER_CLIENT_ID", "user-app")
    monkeypatch.setattr(token_auth_converter, "M2M_CLIENT_ID", "service-app")
    monkeypatch.setattr(CognitoTokenVerifier, "validate_token", lambda _self, token: {
        "client_id": "service-app" if token == "service" else "user-app", "sub": token,
    })
    monkeypatch.setattr(service, "get_membership", lambda tenant, user: TenantMembership(
        Tenant(tenant, "Team", TenantStatus.ACTIVE), user,
        TenantRole.ADMIN if user == "admin" else TenantRole.MEMBER,
        TenantStatus.ACTIVE,
    ) if tenant == TENANT.tenant_id else None)

    class Database:
        def connect(self):
            return nullcontext(self)

        def scalar(self, _):
            return None

    queried = []

    def status(_conn, tenant, _timestamp):
        queried.append(tenant)
        return {"monthly_limit_nusd": 123456789123456789, "warning": False}

    monkeypatch.setattr(store, "writer", Database)
    monkeypatch.setattr(ledger, "status", status)
    app = FastAPI()
    app.include_router(api.router)
    configuration_server_middleware(app, path_prefix="/api/memory")
    client = TestClient(app)
    def get(token, tenant=TENANT.tenant_id):
        return client.get("/tenant-budget", headers={"Authorization": f"Bearer {token}", "X-Tenant-ID": str(tenant)})

    response = get("admin")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["monthly_limit_nusd"] == "123456789123456789"
    assert get("admin", UUID(int=9)).status_code == 403
    assert get("member").status_code == 403
    assert get("service").status_code == 403
    assert queried == [TENANT.tenant_id]
