from agentic_platform.core.db.postgres import write_postgres_db, read_postgres_db
from agentic_platform.core.models.memory_models import (
    SessionContext,
    Memory,
    GetSessionContextRequest,
    GetSessionContextResponse,
    GetMemoriesRequest,
    GetMemoriesResponse,
    CreateMemoryRequest,
    CreateMemoryResponse,
    DeleteMemoryRequest,
    DeleteMemoryResponse,
    UpsertSessionContextRequest,
    UpsertSessionContextResponse
)
from agentic_platform.service.memory_gateway.prompt.create_memory_prompt import CreateMemoryPrompt
from agentic_platform.core.models.llm_models import LLMRequest, LLMResponse, Message
from agentic_platform.core.models.embedding_models import EmbedRequest, EmbedResponse
from agentic_platform.core.formatter.extract_regex_formatter import ExtractRegexFormatter
from agentic_platform.core.client.llm_gateway.llm_gateway_client import LLMGatewayClient
from agentic_platform.core.context.request_context import get_tenant_context
from .errors import SessionRevisionConflict

from sqlalchemy import BigInteger, Float, Identity, MetaData, Table, Column, Text, delete, select, update, DateTime, func, literal_column
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy import and_, desc
from sqlalchemy.exc import ProgrammingError
import uuid
import json
from typing import List
from sqlalchemy.dialects.postgresql import insert
import logging

# Note: WARNING
# Bad things will happen if you change this without migrating existing embeddings to the new embedding space.
EMBEDDING_MODEL: str = "amazon.titan-embed-text-v2:0"

logger = logging.getLogger(__name__)
if not logger.handlers:
    # Add basic configuration if none exists
    logging.basicConfig(level=logging.INFO)

SESSION_CONTEXT_TABLE_NAME: str = 'session_context'
MEMORY_TABLE_NAME: str = 'memory'

metadata = MetaData()
SESSION_CONTEXT_TABLE: Table = Table(
    "session_context", metadata,
    Column('row_id', BigInteger, Identity(), primary_key=True),
    Column('session_id', UUID(as_uuid=True), default=uuid.uuid4),
    Column('tenant_id', UUID(as_uuid=True)),
    Column('revision', BigInteger, server_default="1"),
    Column('user_id', Text, nullable=True),
    Column('agent_id', Text, nullable=True),
    Column('system_prompt', Text),
    Column('messages', JSONB, nullable=False),
    Column('session_metadata', JSONB),
    Column('created_at', DateTime(timezone=True), server_default='now()'),
    Column('updated_at', DateTime(timezone=True), server_default='now()'),
)

MEMORY_TABLE: Table = Table(
    "memory", metadata,
    Column('memory_id', UUID(as_uuid=True), primary_key=True, default=uuid.uuid4),
    Column('tenant_id', UUID(as_uuid=True)),
    Column('session_id', UUID(as_uuid=True)),
    Column('user_id', Text, nullable=True),
    Column('agent_id', UUID(as_uuid=True), nullable=True),
    Column('memory_type', Text, nullable=False, default='general'),
    Column('content', Text, nullable=False),
    Column('embedding_model', Text, nullable=False),
    Column('embedding', Vector(1024)),
    Column('created_at', DateTime(timezone=True), server_default='now()'),
    Column('updated_at', DateTime(timezone=True), server_default='now()'),
)

read_db = read_postgres_db
write_db = write_postgres_db


def _tenant_filter(table, tenant):
    return table.c.tenant_id == tenant.tenant_id if tenant else table.c.tenant_id.is_(None)


def _set_memory_scope(connection, tenant):
    # Transaction-local settings are cleared by commit/rollback before returning
    # the connection to the pool. Missing settings deny every row in RLS.
    connection.exec_driver_sql(
        "SELECT set_config('app.memory_scope', %s, true), "
        "set_config('app.tenant_id', %s, true), set_config('app.user_id', %s, true)",
        ("tenant", str(tenant.tenant_id), tenant.user_id) if tenant else ("legacy", "", ""),
    )


class PGMemoryClient:

    @classmethod
    def get_session_context(cls, request: GetSessionContextRequest) -> GetSessionContextResponse:
        """
        Retrieves session contexts based on user_id or session_id using SQLAlchemy Core.
        """
        tenant = get_tenant_context()
        user_id = tenant.user_id if tenant else request.user_id

        # Start with a base query selecting all columns
        query = select(SESSION_CONTEXT_TABLE)
        # Build conditions list
        conditions = [_tenant_filter(SESSION_CONTEXT_TABLE, tenant)]
        # Add conditions based on request parameters
        if request.session_id:
            conditions.append(SESSION_CONTEXT_TABLE.c.session_id == request.session_id)
        
        if user_id:
            conditions.append(SESSION_CONTEXT_TABLE.c.user_id == user_id)
        
        # Add all conditions to the query if any exist
        query = query.where(and_(*conditions))
        # Add ordering
        query = query.order_by(desc(SESSION_CONTEXT_TABLE.c.created_at))
        
        # Add limit if specified
        if hasattr(request, 'limit') and request.limit:
            query = query.limit(request.limit)
        
        # Execute the query
        with (write_db if request.require_revision else read_db).connect() as conn:
            _set_memory_scope(conn, tenant)
            result = conn.execute(query)
            session_contexts = [dict(row._mapping) for row in result]


        # Convert UUID objects to strings
        for context in session_contexts:
            if 'session_id' in context and isinstance(context['session_id'], uuid.UUID):
                context['session_id'] = str(context['session_id'])

        contexts: List[SessionContext] = [SessionContext(**c) for c in session_contexts]
        return GetSessionContextResponse(results=contexts)
    
    @classmethod
    def upsert_session_context(cls, request: UpsertSessionContextRequest) -> UpsertSessionContextResponse:
        """
        Upserts a session context using SQLAlchemy's PostgreSQL dialect.
        Updates all non-primary key fields on conflict.
        """
        tenant = get_tenant_context()
        context = request.session_context
        data = context.model_dump(mode="json", exclude={"revision"})
        if tenant:
            data.update(tenant_id=tenant.tenant_id, user_id=tenant.user_id)

        table = SESSION_CONTEXT_TABLE
        owner = table.c.user_id == data["user_id"]
        conflict_columns = [table.c.tenant_id, table.c.session_id] if tenant else [table.c.session_id]
        conflict_index = table.c.tenant_id.is_not(None) if tenant else table.c.tenant_id.is_(None)
        values = {
            key: data[key]
            for key in ("agent_id", "system_prompt", "messages", "session_metadata")
        }
        values.update(updated_at=func.now(), revision=table.c.revision + 1)
        expected = request.expected_revision

        if expected is None:
            stmt = insert(table).values(data).on_conflict_do_update(
                index_elements=conflict_columns, index_where=conflict_index, set_=values, where=owner,
            )
        elif expected == 0:
            stmt = insert(table).values(data).on_conflict_do_nothing(
                index_elements=conflict_columns, index_where=conflict_index,
            )
        else:
            stmt = update(table).where(
                _tenant_filter(table, tenant), table.c.session_id == data["session_id"],
                owner, table.c.revision == expected,
            ).values(values)

        with write_db.connect() as conn:
            _set_memory_scope(conn, tenant)
            try:
                result = conn.execute(stmt.returning(table.c.revision))
            except ProgrammingError as error:
                sqlstate = getattr(error.orig, "pgcode", None) or getattr(error.orig, "sqlstate", None)
                if sqlstate != "42501" or tenant is None:
                    raise
                conn.rollback()
                # RLS can reject a conflict with another actor's row before
                # evaluating the ownership predicate on ON CONFLICT.
                raise PermissionError("Session context is unavailable to this actor") from error
            if result.rowcount == 0:
                conn.rollback()
                if expected is not None:
                    raise SessionRevisionConflict("The session changed; reload it and retry")
                raise PermissionError("Session context belongs to a different user")
            revision = result.scalar_one()
            conn.commit()

        return UpsertSessionContextResponse(
            session_context=context.model_copy(update={"user_id": data["user_id"], "revision": revision})
        )

    @classmethod
    def get_memories(cls, request: GetMemoriesRequest) -> GetMemoriesResponse:
        """
        Retrieves memories based on user_id, session_id, or agent_id using SQLAlchemy Core.
        """
        tenant = get_tenant_context()
        user_id = tenant.user_id if tenant else request.user_id
        query = select(MEMORY_TABLE)
        similarity = None
        if request.embedding:
            distance = literal_column("memory.embedding").op("<=>", return_type=Float())(str(request.embedding))
            similarity = (1 - distance).label("similarity")
            query = query.add_columns(similarity)

        # Build conditions list
        conditions = [_tenant_filter(MEMORY_TABLE, tenant)]
        if request.session_id:
            conditions.append(MEMORY_TABLE.c.session_id == request.session_id)
        if user_id:
            conditions.append(MEMORY_TABLE.c.user_id == user_id)
        if request.agent_id:
            # Convert agent_id to UUID if it's not already a UUID
            agent_id = request.agent_id
            if agent_id and not isinstance(agent_id, uuid.UUID):
                try:
                    agent_id = uuid.UUID(agent_id)
                except ValueError:
                    # If agent_id is not a valid UUID string, generate a new UUID based on the string
                    agent_id = uuid.uuid5(uuid.NAMESPACE_DNS, agent_id)
            conditions.append(MEMORY_TABLE.c.agent_id == agent_id)

        # Add memory_type condition if present
        if hasattr(request, 'memory_type') and request.memory_type:
            conditions.append(MEMORY_TABLE.c.memory_type == request.memory_type)
        
        # Add all conditions to the query if any exist
        query = query.where(and_(*conditions))
        # Add ordering
        if similarity is not None:
            query = query.order_by(similarity.desc())
        else:
            query = query.order_by(desc(MEMORY_TABLE.c.created_at))

        # Add limit if specified    
        if hasattr(request, 'limit') and request.limit:
            query = query.limit(request.limit)
        
        # Execute the query
        with read_db.connect() as conn:
            _set_memory_scope(conn, tenant)
            result = conn.execute(query)
            memories = [dict(row._mapping) for row in result]
        
        # Convert UUID objects to strings
        for memory in memories:
            if 'memory_id' in memory and isinstance(memory['memory_id'], uuid.UUID):
                memory['memory_id'] = str(memory['memory_id'])
            if 'session_id' in memory and isinstance(memory['session_id'], uuid.UUID):
                memory['session_id'] = str(memory['session_id'])
            if 'agent_id' in memory and isinstance(memory['agent_id'], uuid.UUID):
                memory['agent_id'] = str(memory['agent_id'])
        
        memory_objects = [Memory(**m) for m in memories]
        return GetMemoriesResponse(memories=memory_objects)

    @classmethod
    def create_memory(cls, request: CreateMemoryRequest) -> CreateMemoryResponse:
        """
        This class is interesting. We first need to call an LLM to get something "embeddable" from the history.
        Then we need to store the history, and then we need to embed the history and store the embedding.
        """
        tenant = get_tenant_context()

        # Get the session context from the request
        if not request.session_context.get_messages():
            raise ValueError("No messages found in session context")
        
        # Convert the messages to a JSON string
        # First convert Message objects to dictionaries using model_dump()
        messages_dict = [message.model_dump() for message in request.session_context.get_messages()]
        interaction_json: str = json.dumps(messages_dict)

        # Construct our memory prompt from our prompt library.
        # Note: This prompt returns XML which we need to regex out before embedding it.
        memory_prompt: CreateMemoryPrompt = CreateMemoryPrompt(
            inputs={"interaction_json": interaction_json}
        )
        
        llm_request: LLMRequest = LLMRequest(
            model_id=memory_prompt.model_id,
            system_prompt=memory_prompt.system_prompt,
            messages=[Message(role="user", text=memory_prompt.user_prompt)],
            hyperparams=memory_prompt.hyperparams
        )

        # Generate the memory from the LLM.
        memory_response: LLMResponse = LLMGatewayClient.chat_invoke(llm_request)

        # Extract the memory from the LLM response.
        memory_content: str | None = ExtractRegexFormatter.extract_response(
            memory_response.text, 
            r'<memory>(.*?)</memory>'
        )

        if not memory_content:
            raise Exception("No memory content found in LLM response")

        embedding_request: EmbedRequest = EmbedRequest(
            text=memory_content,
            model_id=EMBEDDING_MODEL
        )

        # No need to set auth token in local environment as the BedrockGatewayClient
        # will now use IAM credentials directly
            
        embedding_response: EmbedResponse = LLMGatewayClient.embed_invoke(embedding_request)

        # Convert messages to JSON string for content field
        messages_dict = [message.model_dump() for message in request.session_context.get_messages()]
        messages_json = json.dumps(messages_dict)
        
        # Convert agent_id to UUID if it's not already a UUID
        agent_id = request.agent_id
        if agent_id and not isinstance(agent_id, uuid.UUID):
            try:
                agent_id = uuid.UUID(agent_id)
            except ValueError:
                # If agent_id is not a valid UUID string, generate a new UUID based on the string
                agent_id = uuid.uuid5(uuid.NAMESPACE_DNS, agent_id)
        
        memory: Memory = Memory(
            session_id=request.session_id,
            user_id=tenant.user_id if tenant else request.user_id,
            agent_id=str(agent_id),  # Convert UUID back to string for the model
            content=messages_json,  # Use JSON string instead of Message objects
            embedding_model=EMBEDDING_MODEL,  # Add the embedding model
            embedding=embedding_response.embedding
        )

        # Prepare the data for insertion, ensuring agent_id is a UUID object
        memory_data = memory.model_dump()
        if tenant:
            memory_data["tenant_id"] = tenant.tenant_id
        # Remove the similarity field as it's not a column in the database table
        memory_data.pop('similarity', None)
            
        if 'agent_id' in memory_data and memory_data['agent_id']:
            # Convert string agent_id back to UUID for database insertion
            memory_data['agent_id'] = agent_id
            
        with write_db.connect() as conn:
            _set_memory_scope(conn, tenant)
            conn.execute(
                insert(MEMORY_TABLE).values(memory_data)
            )
            conn.commit()

        return CreateMemoryResponse(memory=memory)

    @classmethod
    def delete_memory(cls, request: DeleteMemoryRequest, user_id: str) -> DeleteMemoryResponse:
        tenant = get_tenant_context()
        if tenant is not None:
            user_id = tenant.user_id
        if not user_id:
            return DeleteMemoryResponse(deleted=False)
        try:
            session_id = uuid.UUID(request.session_id)
            memory_id = uuid.UUID(request.memory_id)
        except ValueError:
            return DeleteMemoryResponse(deleted=False)

        table = MEMORY_TABLE
        statement = delete(table).where(
            _tenant_filter(table, tenant),
            table.c.user_id == user_id,
            table.c.session_id == session_id,
            table.c.memory_id == memory_id,
        )
        with write_db.connect() as conn:
            _set_memory_scope(conn, tenant)
            deleted = conn.execute(statement).rowcount == 1
            conn.commit()
        return DeleteMemoryResponse(deleted=deleted)
