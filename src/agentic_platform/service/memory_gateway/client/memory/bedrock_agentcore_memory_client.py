from agentic_platform.core.models.memory_models import (
    GetSessionContextRequest,
    GetSessionContextResponse,
    UpsertSessionContextRequest,
    UpsertSessionContextResponse,
    GetMemoriesRequest,
    GetMemoriesResponse,
    CreateMemoryRequest,
    CreateMemoryResponse,
    DeleteMemoryRequest,
    DeleteMemoryResponse,
    SessionContext,
    Memory,
    Message
)
from bedrock_agentcore.memory import MemoryClient
from hashlib import sha256
import os
import logging
from botocore.exceptions import ClientError
import json
from datetime import datetime
from agentic_platform.core.context.request_context import get_tenant_context
from .errors import SessionRevisionUnsupported

logger = logging.getLogger(__name__)
if not logger.handlers:
    # Add basic configuration if none exists
    logging.basicConfig(level=logging.INFO)

class BedrockAgentCoreMemoryClient:
    _client = None
    _memory_id = None
    
    @classmethod
    def _get_client(cls):
        if cls._client is None:
            region = os.environ.get("AWS_DEFAULT_REGION")
            cls._client = MemoryClient(region_name=region)
        return cls._client
    
    @classmethod
    def _get_memory_id(cls):
        tenant_resource = os.environ.get("BEDROCK_AGENTCORE_TENANT_MEMORY_ID")
        if get_tenant_context() is not None:
            if not tenant_resource:
                raise RuntimeError("Tenant AgentCore memory resource is not configured")
            return tenant_resource

        if cls._memory_id is None:
            # Retain legacy discovery while excluding the dedicated tenant resource.
            cls._memory_id = os.environ.get("BEDROCK_AGENTCORE_MEMORY_ID")
            if not cls._memory_id:
                memories = cls._get_client().list_memories()
                cls._memory_id = next(
                    (memory["id"] for memory in memories if memory.get("id") and memory["id"] != tenant_resource),
                    None,
                )
                if not cls._memory_id:
                    memory = cls._get_client().create_memory(
                        name="AgenticPlatformMemory",
                        description="Memory for agentic platform conversations",
                    )
                    cls._memory_id = memory.get("id")
        if cls._memory_id == tenant_resource:
            raise RuntimeError("The tenant AgentCore memory resource cannot serve legacy requests")
        return cls._memory_id

    @staticmethod
    def _scope(user_id: str | None, session_id: str) -> tuple[str, str, str]:
        tenant = get_tenant_context()
        if tenant is None:
            return user_id or "default_user", user_id or "default_user", session_id
        actor = json.dumps([str(tenant.tenant_id), tenant.user_id], separators=(",", ":"))
        session = json.dumps([str(tenant.tenant_id), tenant.user_id, session_id], separators=(",", ":"))
        return tenant.user_id, sha256(actor.encode()).hexdigest(), sha256(session.encode()).hexdigest()

    @staticmethod
    def _conversation(event):
        for payload in event.get("payload", []):
            item = payload.get("conversational") or payload.get("Conversational")
            if not item:
                continue
            content = item.get("content", "")
            if isinstance(content, dict):
                content = content.get("text", "")
            role = item.get("role", "").lower()
            if role in {"user", "assistant"} and isinstance(content, str):
                yield role, content

    @staticmethod
    def _event_time(event):
        timestamp = event.get("eventTimestamp")
        if isinstance(timestamp, datetime):
            return timestamp
        return datetime.fromtimestamp(timestamp / 1000) if timestamp else datetime.now()

    @classmethod
    def get_session_context(cls, request: GetSessionContextRequest) -> GetSessionContextResponse:
        """
        Retrieves session contexts based on user_id or session_id using Bedrock AgentCore Memory.
        """
        if request.require_revision:
            raise SessionRevisionUnsupported("Conditional history requires PostgreSQL")
        
        if not request.session_id:
            # If no session_id is provided, we can't retrieve the context
            return GetSessionContextResponse(results=[])
        
        user_id, actor_id, session_id = cls._scope(request.user_id, request.session_id)
        memory_id = cls._get_memory_id()
        
        try:
            # List events from Bedrock AgentCore Memory
            events = cls._get_client().list_events(
                memory_id=memory_id,
                actor_id=actor_id,
                session_id=session_id
            )
            
            if not events:
                return GetSessionContextResponse(results=[])
            
            messages = [
                Message.from_text(role, text)
                for event in events for role, text in cls._conversation(event)
            ]

            # Create a session context from the messages
            session_context = SessionContext(
                session_id=request.session_id,
                user_id=user_id,
                agent_id=None,  # Agent ID is not stored in Bedrock AgentCore Memory
                messages=messages,
                system_prompt=None,  # System prompt is not stored in Bedrock AgentCore Memory
                session_metadata={}
            )
            
            return GetSessionContextResponse(results=[session_context])
        except Exception as e:
            logger.error("AgentCore session read failed", extra={"error_type": type(e).__name__})
            if get_tenant_context() is not None:
                raise
            return GetSessionContextResponse(results=[])
    
    @classmethod
    def upsert_session_context(cls, request: UpsertSessionContextRequest) -> UpsertSessionContextResponse:
        """
        Upserts a session context using Bedrock AgentCore Memory.
        """
        if request.expected_revision is not None:
            raise SessionRevisionUnsupported("Conditional history requires PostgreSQL")
        
        session_context = request.session_context
        
        user_id, actor_id, session_id = cls._scope(session_context.user_id, session_context.session_id)
        memory_id = cls._get_memory_id()
        
        try:
            # Convert messages to Bedrock AgentCore Memory format
            messages = []
            for msg in session_context.messages:
                role = msg.role.upper()  # Bedrock AgentCore Memory uses uppercase roles
                text = msg.text if msg.text else ""
                messages.append((text, role))
            
            # Create event in Bedrock AgentCore Memory
            if messages:
                cls._get_client().create_event(
                    memory_id=memory_id,
                    actor_id=actor_id,
                    session_id=session_id,
                    messages=messages
                )
            
            return UpsertSessionContextResponse(session_context=session_context.model_copy(update={"user_id": user_id}))
        except Exception as e:
            logger.error("AgentCore session write failed", extra={"error_type": type(e).__name__})
            raise
    
    @classmethod
    def get_memories(cls, request: GetMemoriesRequest) -> GetMemoriesResponse:
        """
        Retrieves memories based on user_id, session_id, or agent_id using Bedrock AgentCore Memory.
        """
        
        if not request.session_id:
            # If no session_id is provided, we can't retrieve memories
            return GetMemoriesResponse(memories=[])
        
        user_id, actor_id, session_id = cls._scope(request.user_id, request.session_id)
        memory_id = cls._get_memory_id()
        
        try:
            # List events from Bedrock AgentCore Memory
            events = cls._get_client().list_events(
                memory_id=memory_id,
                actor_id=actor_id,
                session_id=session_id,
                max_results=request.limit if hasattr(request, 'limit') else 10
            )
            
            if not events:
                return GetMemoriesResponse(memories=[])
            
            # Convert events to memories
            memories = []
            for event in events:
                content_str = "\n".join(f"{role}: {text}" for role, text in cls._conversation(event))

                memory = Memory(
                    memory_id=event["eventId"],
                    session_id=request.session_id,
                    user_id=user_id,
                    agent_id=request.agent_id if request.agent_id else "default_agent",
                    content=content_str,
                    embedding_model="bedrock_agentcore",
                    created_at=cls._event_time(event),
                    updated_at=cls._event_time(event)
                )
                
                memories.append(memory)
            
            return GetMemoriesResponse(memories=memories)
        except Exception as e:
            logger.error("AgentCore memory read failed", extra={"error_type": type(e).__name__})
            if get_tenant_context() is not None:
                raise
            return GetMemoriesResponse(memories=[])
    
    @classmethod
    def create_memory(cls, request: CreateMemoryRequest) -> CreateMemoryResponse:
        """
        Creates a memory using Bedrock AgentCore Memory.
        """
        
        user_id, actor_id, session_id = cls._scope(request.user_id, request.session_id)
        memory_id = cls._get_memory_id()
        
        try:
            # Convert messages to Bedrock AgentCore Memory format
            messages = []
            for msg in request.session_context.messages:
                role = msg.role.upper()  # Bedrock AgentCore Memory uses uppercase roles
                text = msg.text if msg.text else ""
                messages.append((text, role))
            
            # Create event in Bedrock AgentCore Memory
            event = cls._get_client().create_event(
                memory_id=memory_id,
                actor_id=actor_id,
                session_id=session_id,
                messages=messages
            )
            
            # Create a Memory object to return
            # Combine all messages into a single content string
            content = []
            for msg in request.session_context.messages:
                content.append(f"{msg.role}: {msg.text if msg.text else ''}")
            
            content_str = "\n".join(content)
            
            memory = Memory(
                memory_id=event["eventId"],
                session_id=request.session_id,
                user_id=user_id,
                agent_id=request.agent_id,
                content=content_str,
                embedding_model="bedrock_agentcore",
                created_at=datetime.now(),
                updated_at=datetime.now()
            )
            
            return CreateMemoryResponse(memory=memory)
        except Exception as e:
            logger.error("AgentCore memory write failed", extra={"error_type": type(e).__name__})
            raise

    @classmethod
    def delete_memory(cls, request: DeleteMemoryRequest, user_id: str) -> DeleteMemoryResponse:
        _, actor_id, session_id = cls._scope(user_id, request.session_id)
        try:
            # Delete a single event in its scoped session. The SDK's
            # delete_memory() instead deletes the entire AWS resource.
            cls._get_client().gmdp_client.delete_event(
                memoryId=cls._get_memory_id(),
                actorId=actor_id,
                sessionId=session_id,
                eventId=request.memory_id,
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
                return DeleteMemoryResponse(deleted=False)
            raise
        return DeleteMemoryResponse(deleted=True)
