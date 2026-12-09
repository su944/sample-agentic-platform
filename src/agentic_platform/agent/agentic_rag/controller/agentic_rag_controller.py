"""Controller for handling agentic chat requests."""

from contextlib import aclosing
from typing import AsyncGenerator
from starlette.concurrency import run_in_threadpool

from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.streaming_models import StreamEvent
from agentic_platform.agent.agentic_rag.agent.agentic_rag_agent import StrandsAgenticRagAgent


async def invoke(request: AgenticRequest) -> AgenticResponse:
    """Invoke the agent with a standard response."""
    if request.stream:
        raise ValueError("Streaming requests should use the /stream endpoint")
    return await run_in_threadpool(lambda: StrandsAgenticRagAgent().invoke(request))


async def create_stream(request: AgenticRequest) -> AsyncGenerator[StreamEvent, None]:
    """Create a streaming response for the agent."""
    async with aclosing(StrandsAgenticRagAgent().invoke_stream(request)) as stream:
        async for stream_event in stream:
            yield stream_event
