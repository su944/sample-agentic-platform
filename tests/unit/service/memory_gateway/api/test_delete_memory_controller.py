from unittest.mock import patch

import pytest
from fastapi import HTTPException

from agentic_platform.core.models.memory_models import DeleteMemoryRequest, DeleteMemoryResponse
from agentic_platform.service.memory_gateway.api.delete_memory_controller import DeleteMemoryController

REQUEST = DeleteMemoryRequest(session_id="session", memory_id="record", user_id="spoofed", tenant_id="spoofed")


def test_delete_passes_verified_caller(caller_auth):
    with patch("agentic_platform.service.memory_gateway.api.delete_memory_controller.MemoryClient.delete_memory") as delete:
        delete.return_value = DeleteMemoryResponse(deleted=True)
        assert DeleteMemoryController.delete_memory(REQUEST).deleted
        delete.assert_called_once_with(REQUEST, caller_auth)
        assert REQUEST.model_dump() == {"session_id": "session", "memory_id": "record"}


def test_delete_hides_missing_or_foreign_record(caller_auth):
    with patch("agentic_platform.service.memory_gateway.api.delete_memory_controller.MemoryClient.delete_memory") as delete:
        delete.return_value = DeleteMemoryResponse(deleted=False)
        with pytest.raises(HTTPException) as caught:
            DeleteMemoryController.delete_memory(REQUEST)
        assert caught.value.status_code == 404


def test_delete_rejects_service_identity(service_auth):
    with patch("agentic_platform.service.memory_gateway.api.delete_memory_controller.MemoryClient.delete_memory") as delete:
        with pytest.raises(HTTPException) as caught:
            DeleteMemoryController.delete_memory(REQUEST)
        assert caught.value.status_code == 403
        delete.assert_not_called()
