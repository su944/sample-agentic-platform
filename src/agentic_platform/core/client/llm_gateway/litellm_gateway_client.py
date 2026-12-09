import requests
import os
import httpx
from fastapi import HTTPException
from typing import Dict, Optional, Generator, AsyncGenerator

from agentic_platform.core.models.llm_models import LLMResponse, LLMRequest
from agentic_platform.core.models.embedding_models import EmbedRequest, EmbedResponse
from agentic_platform.core.context.request_context import get_tenant_context
from agentic_platform.core.budget.ledger import ModelCall
from agentic_platform.core.quota.model_usage import accounting, async_accounting
from agentic_platform.core.converter.litellm_converters import LiteLLMRequestConverter, LiteLLMResponseConverter
from agentic_platform.core.models.llm_models import LiteLLMClientInfo


# Default to localhost:4000 if not specified
LITELLM_API_ENDPOINT = os.getenv('LITELLM_API_ENDPOINT', 'http://localhost:4000')
LITELLM_API_KEY = os.getenv('LITELLM_KEY')
TENANT_GENERATION_OPTIONS = frozenset({
    "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop",
    "frequency_penalty", "presence_penalty", "seed",
})


class LiteLLMGatewayClient:
    """
    A client for interacting with the LiteLLM API gateway.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the LiteLLM Gateway Client.
        """
        self.api_endpoint = LITELLM_API_ENDPOINT
        self.api_key = api_key or LITELLM_API_KEY
        
    def _get_headers(self) -> Dict[str, str]:
        """Get headers for API requests"""
        # Try to get auth token from context, fall back to configured API key
        auth_token = self.api_key
        
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {auth_token}"
        }
    
    @staticmethod
    def _observe_response(usage, response):
        headers = getattr(response, "headers", {})
        usage.observe_reference(headers.get("x-litellm-call-id") or headers.get("x-request-id"))

    def _tenant_request_options(self) -> dict:
        if get_tenant_context() is None:
            return {}
        return {"timeout": (5, 30), "allow_redirects": False}

    @staticmethod
    def _payload(request: LLMRequest) -> dict:
        if get_tenant_context() is None:
            return LiteLLMRequestConverter.convert_llm_request(request)
        options = dict(request.hyperparams)
        if "maxTokens" in options and "max_tokens" not in options:
            options["max_tokens"] = options.pop("maxTokens")
        if options.keys() - TENANT_GENERATION_OPTIONS:
            # The generic converter merges options into the request payload.
            # Tenant options must not replace the priced model or enable fan-out.
            raise HTTPException(status_code=400, detail="Unsupported tenant model option")
        return LiteLLMRequestConverter.convert_llm_request(request.model_copy(update={"hyperparams": options}))

    @classmethod
    def _stream_payload(cls, request: LLMRequest) -> dict:
        payload = cls._payload(request)
        payload["stream"] = True
        if get_tenant_context() is not None:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _checked_json(response) -> dict:
        if response.status_code != 200:
            details = f" - {response.text}" if get_tenant_context() is None else ""
            raise RuntimeError(f"LiteLLM API error: {response.status_code}{details}")
        return response.json()

    def chat_invoke(self, request: LLMRequest) -> LLMResponse:
        payload = self._payload(request)
        with accounting(ModelCall("litellm", request.model_id)) as usage:
            response = requests.post(
                f"{self.api_endpoint}/v1/chat/completions",
                headers=self._get_headers(), json=payload, **self._tenant_request_options(),
            )
            self._observe_response(usage, response)
            result = self._checked_json(response)
            usage.observe_reference(result.get("id"))
            usage.observe(result.get("usage"))
            usage.observe_response_cost(getattr(response, "headers", {}).get("x-litellm-response-cost"))
            return LiteLLMResponseConverter.to_llm_response(result)

    def chat_invoke_stream(self, request: LLMRequest) -> Generator[LLMResponse, None, None]:
        payload = self._stream_payload(request)
        with accounting(ModelCall("litellm", request.model_id)) as usage:
            usage.terminal = False
            response = requests.post(
                f"{self.api_endpoint}/v1/chat/completions",
                headers=self._get_headers(), json=payload, stream=True, **self._tenant_request_options(),
            )
            try:
                self._observe_response(usage, response)
                if response.status_code != 200:
                    self._checked_json(response)
                state = {}
                for line in response.iter_lines(decode_unicode=True):
                    chunk = LiteLLMResponseConverter.parse_streaming_line(line) if line else None
                    if chunk and chunk.get("done"):
                        usage.terminal = True
                    elif chunk:
                        usage.observe_reference(chunk.get("id"))
                        usage.observe(chunk.get("usage"))
                        yield LiteLLMResponseConverter.process_streaming_chunk(chunk, state)
            finally:
                response.close()

    async def chat_invoke_stream_async(self, request: LLMRequest) -> AsyncGenerator[LLMResponse, None]:
        payload = self._stream_payload(request)
        async with async_accounting(ModelCall("litellm", request.model_id)) as usage:
            usage.terminal = False
            async with httpx.AsyncClient() as client:
                async with client.stream(
                    "POST", f"{self.api_endpoint}/v1/chat/completions",
                    headers=self._get_headers(), json=payload,
                ) as response:
                    self._observe_response(usage, response)
                    if response.status_code != 200:
                        details = ""
                        if get_tenant_context() is None:
                            details = f" - {(await response.aread()).decode()}"
                        raise RuntimeError(f"LiteLLM API error: {response.status_code}{details}")
                    state = {}
                    async for line in response.aiter_lines():
                        chunk = LiteLLMResponseConverter.parse_streaming_line(line) if line else None
                        if chunk and chunk.get("done"):
                            usage.terminal = True
                        elif chunk:
                            usage.observe_reference(chunk.get("id"))
                            usage.observe(chunk.get("usage"))
                            yield LiteLLMResponseConverter.process_streaming_chunk(chunk, state)

    def embed_invoke(self, request: EmbedRequest) -> EmbedResponse:
        payload = {"model": request.model_id, "input": request.text}
        with accounting(ModelCall("litellm", request.model_id, "embedding")) as usage:
            response = requests.post(
                f"{self.api_endpoint}/v1/embeddings",
                headers=self._get_headers(), json=payload, **self._tenant_request_options(),
            )
            self._observe_response(usage, response)
            result = self._checked_json(response)
            usage.observe(result.get("usage"), embedding=True)
            usage.observe_response_cost(getattr(response, "headers", {}).get("x-litellm-response-cost"))
            items = result.get("data", [])
            return EmbedResponse(embedding=items[0].get("embedding", []) if items else [])

    def get_client(self) -> LiteLLMClientInfo:
        """
        Return a simple client object that can be used with other libraries.
        This is a placeholder since LiteLLM doesn't have a direct client library like boto3.
        """
        # Return a simple object with the API endpoint and headers

        return LiteLLMClientInfo(
            api_key=self.api_key,
            api_endpoint=f"{self.api_endpoint}/v1"
        )
