from fastapi import HTTPException

from agentic_platform.core.models.memory_models import DeleteMemoryRequest, DeleteMemoryResponse
from agentic_platform.service.memory_gateway.api.caller_identity import get_caller_user_id
from agentic_platform.service.memory_gateway.client.memory.memory_client import MemoryClient


class DeleteMemoryController:
    @staticmethod
    def delete_memory(request: DeleteMemoryRequest) -> DeleteMemoryResponse:
        result = MemoryClient.delete_memory(request, get_caller_user_id())
        if not result.deleted:
            # Do not distinguish a missing record from a different owner.
            raise HTTPException(status_code=404, detail="Memory not found")
        return result
