"""
FastAPI server for the Strands Glue/Athena agent.
"""
from contextlib import aclosing
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import json
from starlette.concurrency import run_in_threadpool
import uvicorn

from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware
from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.streaming_models import ErrorEvent
from agentic_platform.core.budget.ledger import BudgetExceeded, BudgetUnavailable
from agentic_platform.core.quota.store import QuotaExceeded, QuotaUnavailable
from agentic_platform.core.decorator.api_error_decorator import handle_exceptions
from agentic_platform.agent.strands_glue_athena.agent_controller import AgentController
import logging

# Get logger for this module
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

app = FastAPI(title="Strands Glue/Athena Agent API")

# Essential middleware
configuration_server_middleware(app, path_prefix="/api/strands-glue-athena", execution_paths=("/chat", "/chat/stream"), tenant_blocked_paths=("/chat", "/chat/stream"))

# Essential endpoints
@app.post("/chat", response_model=AgenticResponse)
@handle_exceptions(status_code=500, error_prefix="Strands Glue/Athena Agent API Error")
async def chat(request: AgenticRequest) -> AgenticResponse:
    """
    Chat with the Strands Glue/Athena agent.
    Keep this app server very thin and push all logic to the controller.
    """
    return await run_in_threadpool(AgentController.chat, request)

@app.post("/chat/stream")
@handle_exceptions(status_code=500, error_prefix="Strands Glue/Athena Agent API Error")
async def stream_chat(request: AgenticRequest):
    """
    Stream chat with the Strands Glue/Athena agent.
    """
    async def events():
        try:
            async with aclosing(AgentController.stream_chat(request)) as stream:
                async for event in stream:
                    yield f"data: {json.dumps(event)}\n\n"
        except (QuotaExceeded, QuotaUnavailable, BudgetExceeded, BudgetUnavailable) as error:
            metadata = {"status_code": error.status_code}
            if isinstance(error, (QuotaExceeded, BudgetExceeded)):
                metadata["retry_after"] = error.retry_after
            event = ErrorEvent(session_id=request.session_id or "", error=error.detail, metadata=metadata)
            yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")

@app.get("/health")
async def health():
    """
    Health check endpoint for Kubernetes probes.
    """
    return {"status": "healthy"}

# Run the server with uvicorn
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)  # nosec B104 - Binding to all interfaces within container is intended
