# Continue with regular imports.
from fastapi import FastAPI, Request
from agentic_platform.core.budget.api import router as budget_router
from fastapi.responses import JSONResponse
from agentic_platform.service.memory_gateway.client.memory.errors import SessionRevisionConflict, SessionRevisionUnsupported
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
)
from agentic_platform.core.middleware.configure_middleware import configuration_server_middleware
from agentic_platform.service.memory_gateway.api.delete_memory_controller import DeleteMemoryController
from agentic_platform.service.memory_gateway.api.get_session_controller import GetSessionContextController
from agentic_platform.service.memory_gateway.api.upsert_session_controller import UpsertSessionContextController
from agentic_platform.service.memory_gateway.api.get_memory_controller import GetMemoriesController
from agentic_platform.service.memory_gateway.api.create_memory_controller import CreateMemoryController

app = FastAPI()
app.include_router(budget_router)

# Configure middelware that's common to all servers.
configuration_server_middleware(app, path_prefix="/api/memory-gateway")

@app.exception_handler(SessionRevisionConflict)
async def session_conflict(_request: Request, _error: SessionRevisionConflict) -> JSONResponse:
    return JSONResponse({"detail": "The session changed; reload it and retry"}, status_code=409)


@app.exception_handler(SessionRevisionUnsupported)
async def session_revision_unsupported(_request: Request, _error: SessionRevisionUnsupported) -> JSONResponse:
    return JSONResponse({"detail": "Conditional history requires PostgreSQL"}, status_code=501)


@app.post("/get-session-context")
def get_session_context(request: GetSessionContextRequest) -> GetSessionContextResponse:
    """Get the session context for a given session id."""
    return GetSessionContextController.get_session_context(request)

@app.post("/upsert-session-context")
def upsert_session_context(request: UpsertSessionContextRequest) -> UpsertSessionContextResponse:
    """Upsert the session context for a given session id."""
    return UpsertSessionContextController.upsert_session_context(request)

@app.post("/get-memories")
def get_memories(request: GetMemoriesRequest) -> GetMemoriesResponse:
    """Get the memories for a given session id."""
    return GetMemoriesController.get_memories(request)

@app.post("/create-memory")
def create_memory(request: CreateMemoryRequest) -> CreateMemoryResponse:
    """Create a memory for a given session id."""
    return CreateMemoryController.create_memory(request)

@app.post("/delete-memory")
def delete_memory(request: DeleteMemoryRequest) -> DeleteMemoryResponse:
    """Delete one memory entry owned by the verified caller."""
    return DeleteMemoryController.delete_memory(request)


@app.get("/health")
async def health():
    """
    Health check endpoint for Kubernetes probes.
    """
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=4000)  # nosec B104 - Binding to all interfaces within container is intended