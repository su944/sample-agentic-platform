"""Controller for handling Jira agent requests."""

from contextlib import aclosing
import logging
from starlette.concurrency import run_in_threadpool
from typing import AsyncGenerator

from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.streaming_models import StreamEvent
from agentic_platform.agent.jira_agent.jira_agent import StrandsJiraAgent

logger = logging.getLogger(__name__)


async def invoke(request: AgenticRequest) -> AgenticResponse:
    """Invoke the agent with a standard response."""
    if request.stream:
        raise ValueError("Streaming requests should use the /stream endpoint")
    return await run_in_threadpool(lambda: StrandsJiraAgent().invoke(request))


async def create_stream(request: AgenticRequest) -> AsyncGenerator[StreamEvent, None]:
    """Create a streaming response for the agent."""
    async with aclosing(StrandsJiraAgent().invoke_stream(request)) as stream:
        async for stream_event in stream:
            yield stream_event
