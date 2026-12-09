from uuid import UUID, uuid4

from botocore.exceptions import ClientError

import pytest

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
from agentic_platform.service.memory_gateway.client.memory.bedrock_agentcore_memory_client import (
    BedrockAgentCoreMemoryClient as AgentCore,
)
from agentic_platform.service.memory_gateway.client.memory.errors import SessionRevisionUnsupported


class EventStore:
    def __init__(self):
        self.events = {}
        self.gmdp_client = self

    def create_event(self, memory_id, actor_id, session_id, messages):
        key = (memory_id, actor_id, session_id)
        event = {
            "eventId": str(uuid4()),
            "payload": [{"conversational": {"content": {"text": text}, "role": role}} for text, role in messages],
        }
        self.events.setdefault(key, []).append(event)
        return event

    def delete_event(self, *, memoryId, actorId, sessionId, eventId):
        events = self.events.get((memoryId, actorId, sessionId), [])
        for idx, event in enumerate(events):
            if event["eventId"] == eventId:
                del events[idx]
                return
        raise ClientError({"Error": {"Code": "ResourceNotFoundException"}}, "DeleteEvent")

    def list_events(self, memory_id, actor_id, session_id, **options):
        return self.events.get((memory_id, actor_id, session_id), [])


@pytest.fixture
def event_store(monkeypatch):
    store = EventStore()
    monkeypatch.setattr(AgentCore, "_client", store)
    monkeypatch.setattr(AgentCore, "_memory_id", None)
    monkeypatch.setenv("BEDROCK_AGENTCORE_MEMORY_ID", "legacy-memory")
    monkeypatch.setenv("BEDROCK_AGENTCORE_TENANT_MEMORY_ID", "tenant-memory")
    return store


def test_identical_users_and_sessions_in_tenants_are_isolated(event_store):
    def context(text):
        return SessionContext(session_id="same-session", user_id="spoofed-user", messages=[Message.from_text("user", text)])

    request = GetSessionContextRequest(session_id="same-session", user_id="spoofed-user")
    for tenant_id, text in ((UUID(int=1), "alpha"), (UUID(int=2), "beta")):
        token = tenant_context_var.set(TenantContext(tenant_id, "same-user", TenantRole.MEMBER))
        try:
            assert not AgentCore.get_session_context(request).results
            AgentCore.upsert_session_context(UpsertSessionContextRequest(session_context=context(text)))
            AgentCore.create_memory(CreateMemoryRequest(
                session_id="same-session", user_id="spoofed-user", agent_id="test", session_context=context(text),
            ))
            response = AgentCore.get_session_context(request).results[0]
            assert response.user_id == "same-user"
            assert response.session_id == "same-session"
            assert [message.text for message in response.messages] == [text, text]
            memories = AgentCore.get_memories(GetMemoriesRequest(session_id="same-session")).memories
            assert [memory.content for memory in memories] == [f"user: {text}", f"user: {text}"]
        finally:
            tenant_context_var.reset(token)

    assert len({key[1] for key in event_store.events}) == 2
    assert len({key[2] for key in event_store.events}) == 2
    assert not AgentCore.get_session_context(request).results


def test_tenant_mode_fails_closed_without_resource(event_store, monkeypatch):
    monkeypatch.delenv("BEDROCK_AGENTCORE_TENANT_MEMORY_ID")
    token = tenant_context_var.set(TenantContext(UUID(int=1), "same-user", TenantRole.MEMBER))
    try:
        with pytest.raises(RuntimeError, match="not configured"):
            AgentCore.get_session_context(GetSessionContextRequest(session_id="same-session"))
        with pytest.raises(SessionRevisionUnsupported):
            AgentCore.get_session_context(GetSessionContextRequest(session_id="same-session", require_revision=True))
    finally:
        tenant_context_var.reset(token)


def test_delete_uses_scoped_actor_and_session_and_stable_event_id(event_store):
    request = CreateMemoryRequest(
        session_id="same-session", user_id="same-user", agent_id="test",
        session_context=SessionContext(session_id="same-session", messages=[Message.from_text("user", "private")]),
    )
    tenant_a = TenantContext(UUID(int=1), "same-user", TenantRole.MEMBER)
    tenant_b = TenantContext(UUID(int=2), "same-user", TenantRole.MEMBER)
    token = tenant_context_var.set(tenant_a)
    try:
        a_memory = AgentCore.create_memory(request).memory
        list_request = GetMemoriesRequest(session_id=request.session_id)
        assert AgentCore.get_memories(list_request).memories[0].memory_id == a_memory.memory_id
        delete_a = DeleteMemoryRequest(session_id=request.session_id, memory_id=a_memory.memory_id)
        switch = tenant_context_var.set(tenant_b)
        try:
            b_memory = AgentCore.create_memory(request).memory
            assert not AgentCore.delete_memory(delete_a, "same-user").deleted
            assert [memory.memory_id for memory in AgentCore.get_memories(list_request).memories] == [b_memory.memory_id]
        finally:
            tenant_context_var.reset(switch)
        assert not AgentCore.delete_memory(delete_a.model_copy(update={"session_id": "different"}), "same-user").deleted
        assert AgentCore.get_memories(list_request).memories[0].memory_id == a_memory.memory_id
        assert AgentCore.delete_memory(delete_a, "same-user").deleted
        assert not AgentCore.get_memories(list_request).memories
    finally:
        tenant_context_var.reset(token)
