"""Run each chat turn with a fresh agent and optional versioned history."""

import os
from collections.abc import AsyncGenerator
from contextlib import aclosing
from uuid import UUID, uuid4

from fastapi import HTTPException
from requests import RequestException
from starlette.concurrency import run_in_threadpool

from agentic_platform.agent.agentic_chat.agent.agentic_chat_agent import StrandsAgenticChatAgent
from agentic_platform.core.client.memory_gateway.memory_gateway_client import MemoryGatewayClient
from agentic_platform.core.context.request_context import get_tenant_context
from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.memory_models import (
    GetSessionContextRequest,
    Message,
    SessionContext,
    UpsertSessionContextRequest,
)
from agentic_platform.core.models.streaming_models import DoneEvent, ErrorEvent, StreamEvent, TextDeltaEvent


def _prepare(request: AgenticRequest) -> tuple[AgenticRequest, SessionContext | None]:
    session_id = request.session_id or str(uuid4())
    if get_tenant_context() is None or os.getenv("CHAT_PERSIST_HISTORY", "false").lower() != "true":
        return request.model_copy(update={"session_id": session_id}), None

    try:
        session_id = str(UUID(session_id))
    except ValueError as error:
        raise HTTPException(status_code=422, detail="Persistent chat session ID must be a UUID") from error
    try:
        result = MemoryGatewayClient.get_session_context(
            GetSessionContextRequest(session_id=session_id, require_revision=True)
        )
    except RequestException as error:
        raise _gateway_error(error) from error
    history = result.results[0] if result.results else SessionContext(session_id=session_id)
    if history.session_id != session_id or (result.results and history.revision is None):
        raise HTTPException(status_code=502, detail="Invalid versioned history response")
    return request.model_copy(update={"session_id": session_id}), history


def _gateway_error(error: RequestException) -> HTTPException:
    status = error.response.status_code if error.response is not None else None
    if status == 409:
        return HTTPException(status_code=409, detail="The session changed; reload it and retry")
    if status in (401, 403):
        return HTTPException(status_code=403, detail="Access to session history was denied")
    return HTTPException(status_code=502, detail="Session history is unavailable")


def _save(history: SessionContext, user: Message, assistant: Message) -> None:
    updated = history.model_copy(update={"messages": [*history.messages, user, assistant]})
    try:
        MemoryGatewayClient.upsert_session_context(
            UpsertSessionContextRequest(session_context=updated, expected_revision=history.revision or 0)
        )
    except RequestException as error:
        raise _gateway_error(error) from error


def _invoke(request: AgenticRequest) -> AgenticResponse:
    request, history = _prepare(request)
    agent = StrandsAgenticChatAgent(history.messages if history is not None else ())
    result = agent.invoke(request)
    if history is not None:
        _save(history, request.message, result.message)
    return result


async def invoke(request: AgenticRequest) -> AgenticResponse:
    if request.stream:
        raise ValueError("Streaming requests should use the /stream endpoint")
    return await run_in_threadpool(_invoke, request)


async def create_stream(request: AgenticRequest) -> AsyncGenerator[StreamEvent, None]:
    try:
        request, history = await run_in_threadpool(_prepare, request)
        agent = StrandsAgenticChatAgent(history.messages if history is not None else ())
        chunks: list[str] = []
        done: DoneEvent | None = None

        async with aclosing(agent.invoke_stream(request)) as stream:
            async for event in stream:
                if isinstance(event, ErrorEvent):
                    yield event
                    return
                if history is not None:
                    if isinstance(event, TextDeltaEvent):
                        chunks.append(event.text)
                    elif isinstance(event, DoneEvent):
                        done = event
                        continue
                yield event

        if history is not None and done is not None:
            # A completed turn becomes visible only after the versioned write.
            await run_in_threadpool(_save, history, request.message, Message.from_text("assistant", "".join(chunks)))
            yield done
    except HTTPException as error:
        yield ErrorEvent(session_id=request.session_id or "", error=str(error.detail))
