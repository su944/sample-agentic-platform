import asyncio
import threading
from uuid import UUID

import pytest
from fastapi import HTTPException
from requests import HTTPError, Response

from agentic_platform.agent.agentic_chat.controller import agentic_chat_controller as controller
from agentic_platform.core.context.request_context import tenant_context_var
from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.memory_models import GetSessionContextResponse, Message
from agentic_platform.core.models.streaming_models import DoneEvent, ErrorEvent, TextDeltaEvent
from agentic_platform.core.tenant.models import TenantContext, TenantRole

SESSION_ID = "00000000-0000-4000-8000-000000000016"
TENANT_A = TenantContext(UUID("00000000-0000-4000-8000-000000000001"), "same-user", TenantRole.MEMBER)
TENANT_B = TenantContext(UUID("00000000-0000-4000-8000-000000000002"), "same-user", TenantRole.MEMBER)


class FakeAgent:
    """A stateful stand-in so sharing an agent instance would leak a prior prompt."""

    def __init__(self, history=()):
        self.messages = list(history)

    def invoke(self, request):
        self.messages.append(request.message)
        return AgenticResponse(
            session_id=request.session_id,
            message=Message.from_text("assistant", "|".join(item.text for item in self.messages)),
        )

    async def invoke_stream(self, request):
        reply = self.invoke(request)
        await asyncio.sleep(0)
        yield TextDeltaEvent(session_id=request.session_id, text=reply.text)
        yield DoneEvent(session_id=request.session_id)


@pytest.fixture
def history_gateway(monkeypatch):
    monkeypatch.setenv("CHAT_PERSIST_HISTORY", "true")
    monkeypatch.setattr(controller, "StrandsAgenticChatAgent", FakeAgent)
    histories = {}
    lock = threading.Lock()

    def key(session_id):
        context = tenant_context_var.get()
        return (context.tenant_id, context.user_id, session_id)

    def read(request):
        assert request.require_revision
        with lock:
            record = histories.get(key(request.session_id))
            return GetSessionContextResponse(results=[record.model_copy(deep=True)] if record else [])

    def write(request):
        with lock:
            record = histories.get(key(request.session_context.session_id))
            revision = record.revision if record else 0
            if revision != request.expected_revision:
                response = Response()
                response.status_code = 409
                raise HTTPError(response=response)
            histories[key(request.session_context.session_id)] = request.session_context.model_copy(
                update={"revision": revision + 1}, deep=True,
            )

    monkeypatch.setattr(controller.MemoryGatewayClient, "get_session_context", read)
    monkeypatch.setattr(controller.MemoryGatewayClient, "upsert_session_context", write)
    return histories


async def invoke_as(tenant, text):
    token = tenant_context_var.set(tenant)
    try:
        return await controller.invoke(AgenticRequest.from_text(text, session_id=SESSION_ID))
    finally:
        tenant_context_var.reset(token)


@pytest.mark.asyncio
async def test_same_user_and_session_across_tenants(history_gateway):
    a, b = await asyncio.gather(invoke_as(TENANT_A, "a"), invoke_as(TENANT_B, "b"))
    assert (a.text, b.text) == ("a", "b")
    assert (await invoke_as(TENANT_A, "again")).text == "a|a|again"
    assert (await invoke_as(TENANT_B, "again")).text == "b|b|again"
    assert len(history_gateway) == 2


@pytest.mark.asyncio
async def test_concurrent_writes_to_same_tenant_session_do_not_overwrite(history_gateway, monkeypatch):
    barrier = threading.Barrier(2)

    class ConcurrentAgent(FakeAgent):
        def invoke(self, request):
            barrier.wait(timeout=5)
            return super().invoke(request)

    monkeypatch.setattr(controller, "StrandsAgenticChatAgent", ConcurrentAgent)
    results = await asyncio.gather(invoke_as(TENANT_A, "one"), invoke_as(TENANT_A, "two"), return_exceptions=True)
    assert sum(isinstance(result, AgenticResponse) for result in results) == 1
    assert [error.status_code for error in results if isinstance(error, HTTPException)] == [409]
    assert len(next(iter(history_gateway.values())).messages) == 2


@pytest.mark.asyncio
async def test_single_tenant_stateless_invocations_do_not_use_gateway(history_gateway):
    assert (await invoke_as(None, "first")).text == "first"
    assert (await invoke_as(None, "second")).text == "second"
    assert not history_gateway


@pytest.mark.asyncio
async def test_stream_conflict_emits_error_without_success(history_gateway, monkeypatch):
    def conflict(*args):
        raise HTTPException(409, "stale")

    monkeypatch.setattr(controller, "_save", conflict)
    token = tenant_context_var.set(TENANT_A)
    try:
        events = [event async for event in controller.create_stream(
            AgenticRequest.from_text("text", session_id=SESSION_ID, stream=True)
        )]
    finally:
        tenant_context_var.reset(token)
    assert isinstance(events[-1], ErrorEvent)
    assert not any(isinstance(event, DoneEvent) for event in events)


@pytest.mark.asyncio
async def test_cancelled_stream_does_not_persist_partial_history(history_gateway):
    from contextlib import aclosing

    token = tenant_context_var.set(TENANT_A)
    try:
        request = AgenticRequest.from_text("unfinished", session_id=SESSION_ID, stream=True)
        async with aclosing(controller.create_stream(request)) as stream:
            assert isinstance(await anext(stream), TextDeltaEvent)
    finally:
        tenant_context_var.reset(token)
    assert not history_gateway


@pytest.mark.asyncio
async def test_concurrent_streams_isolate_separate_sessions_and_tenants(history_gateway):
    second_session = "00000000-0000-4000-8000-000000000017"

    async def stream_as(tenant, session_id, text):
        token = tenant_context_var.set(tenant)
        try:
            request = AgenticRequest.from_text(text, session_id=session_id, stream=True)
            return [event async for event in controller.create_stream(request)]
        finally:
            tenant_context_var.reset(token)

    left, right, other_tenant = await asyncio.gather(
        stream_as(TENANT_A, SESSION_ID, "left"),
        stream_as(TENANT_A, second_session, "right"),
        stream_as(TENANT_B, SESSION_ID, "other tenant"),
    )
    for events, expected in [(left, "left"), (right, "right"), (other_tenant, "other tenant")]:
        assert [event.text for event in events if isinstance(event, TextDeltaEvent)] == [expected]
        assert isinstance(events[-1], DoneEvent)
    assert len(history_gateway) == 3
