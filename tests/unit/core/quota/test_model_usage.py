from uuid import UUID, uuid4

import pytest

from agentic_platform.core.budget.ledger import ModelCall
from agentic_platform.core.client.llm_gateway import litellm_gateway_client as llm
from agentic_platform.core.context.request_context import tenant_context_var
from agentic_platform.core.models.embedding_models import EmbedRequest
from agentic_platform.core.quota import store
from agentic_platform.core.quota.model_usage import accounting, async_accounting
from agentic_platform.core.tenant.models import TenantContext, TenantRole

TENANT = TenantContext(UUID(int=1), "user", TenantRole.MEMBER)


@pytest.fixture
def tracked(monkeypatch):
    events = []
    reservation = store.Reservation(TENANT.tenant_id, uuid4())

    def reserve(tenant_id, call):
        events.append(("reserve", tenant_id))
        return reservation

    monkeypatch.setattr(store, "reserve_tokens", reserve)
    monkeypatch.setattr(store, "settle_tokens", lambda item, total, *args: events.append(("settle", item, total)))
    reset = tenant_context_var.set(TENANT)
    try:
        yield events
    finally:
        tenant_context_var.reset(reset)


def test_missing_usage_keeps_reservation(tracked):
    with pytest.raises(RuntimeError), accounting(ModelCall("litellm", "model")):
        raise RuntimeError("upstream disconnected")
    assert tracked[0] == ("reserve", TENANT.tenant_id)
    assert tracked[-1][2] is None


@pytest.mark.asyncio
async def test_cumulative_usage_is_not_counted_twice(tracked):
    async with async_accounting(ModelCall("litellm", "model")) as usage:
        usage.observe({"totalTokens": 42})
        usage.observe({"total_tokens": 42})
        usage.observe({"totalTokens": 30})
    assert len(tracked) == 2
    assert tracked[-1][2] == 42


def test_litellm_embeddings_report_authoritative_use(tracked, monkeypatch):
    class Response:
        status_code = 200

        def json(self):
            return {"data": [{"embedding": [0.1]}], "usage": {"total_tokens": 11}}

    def post(*args, **kwargs):
        assert tracked[-1] == ("reserve", TENANT.tenant_id)
        assert kwargs["allow_redirects"] is False
        return Response()

    monkeypatch.setattr(llm.requests, "post", post)
    request = EmbedRequest(model_id="amazon.titan-embed-text-v2:0", text="item")
    assert llm.LiteLLMGatewayClient(api_key="stub-token").embed_invoke(request).embedding == [0.1]
    assert tracked[-1][2] == 11


def test_token_rejection_never_dispatches(tracked, monkeypatch):
    def exhausted(_, call):
        raise store.QuotaExceeded("token", 17)

    def unexpected(*args, **kwargs):
        pytest.fail("Upstream call escaped admission")

    monkeypatch.setattr(store, "reserve_tokens", exhausted)
    monkeypatch.setattr(llm.requests, "post", unexpected)
    request = EmbedRequest(model_id="amazon.titan-embed-text-v2:0", text="item")
    with pytest.raises(store.QuotaExceeded) as caught:
        llm.LiteLLMGatewayClient(api_key="stub-token").embed_invoke(request)
    assert caught.value.headers == {"Retry-After": "17"}
    assert not tracked


@pytest.mark.asyncio
async def test_strands_counts_one_provider_stream_for_bedrock_and_openai(tracked, monkeypatch):
    from agentic_platform.core.quota.strands_models import QuotaBedrockModel, QuotaOpenAIModel
    from strands.models.bedrock import BedrockModel
    from strands.models.openai import OpenAIModel

    async def provider(_self):
        assert tracked[-1] == ("reserve", TENANT.tenant_id)
        yield {"contentBlockDelta": {}}
        yield {"metadata": {"usage": {"inputTokens": 8, "outputTokens": 4}}}

    monkeypatch.setattr(OpenAIModel, "stream", provider)
    monkeypatch.setattr(BedrockModel, "stream", provider)
    for model in (QuotaOpenAIModel, QuotaBedrockModel):
        instance = model.__new__(model)
        instance.config = {"model_id": "model"}
        assert len([event async for event in instance.stream()]) == 2
        assert tracked[-1][2] == 12
    assert [event[0] for event in tracked] == ["reserve", "settle", "reserve", "settle"]


def test_litellm_stream_requests_usage_and_disconnection_keeps_charge(tracked, monkeypatch):
    from agentic_platform.core.models.llm_models import LLMRequest

    class Response:
        status_code = 200
        closed = False

        def iter_lines(self, **kwargs):
            yield 'data: {"id":"first","choices":[]}'
            yield 'data: {"id":"last","choices":[],"usage":{"total_tokens":73}}'

        def close(self):
            self.closed = True

    response = Response()

    def post(*args, **kwargs):
        assert kwargs["json"]["stream_options"] == {"include_usage": True}
        return response

    monkeypatch.setattr(llm.requests, "post", post)
    request = LLMRequest(system_prompt="", messages=[], model_id="model", hyperparams={})
    stream = llm.LiteLLMGatewayClient(api_key="stub-token").chat_invoke_stream(request)
    next(stream)
    stream.close()
    assert response.closed
    assert tracked[-1][2] is None
