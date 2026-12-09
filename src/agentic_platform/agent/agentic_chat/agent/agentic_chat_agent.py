"""Agentic Chat Agent implementation using Strands."""

from contextlib import aclosing
import logging
from collections.abc import AsyncGenerator, Sequence

from strands import Agent
from strands.types.content import Message as StrandsMessage
from strands_tools import calculator
from agentic_platform.core.quota.strands_models import QuotaOpenAIModel
from agentic_platform.core.models.model_config import SONNET_LITELLM_MODEL_ID

from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.memory_models import Message, TextContent
from agentic_platform.core.models.streaming_models import ErrorEvent, StreamEvent
from agentic_platform.core.budget.ledger import BudgetExceeded, BudgetUnavailable
from agentic_platform.core.quota.store import QuotaExceeded, QuotaUnavailable
from agentic_platform.agent.agentic_chat.streaming.strands_converter import StrandsStreamingConverter
from agentic_platform.core.client.llm_gateway.llm_gateway_client import LLMGatewayClient, LiteLLMClientInfo

logger = logging.getLogger(__name__)


class StrandsAgenticChatAgent:
    """Agent implementation using Strands framework."""

    def __init__(self, history: Sequence[Message] = ()):
        """Initialize the agent with the Strands framework."""

        # Grab the proxy URL from our gateway client. 
        litellm_info: LiteLLMClientInfo = LLMGatewayClient.get_client_info()

        # To use the LiteLLM proxy, you need to use teh OpenAIModel. The default
        # litellm object uses the LiteLLM SDK which has name conflicts when trying
        # to use the proxy so it's preferred to use the OpenAIModel type when calling
        # the actual proxy vs. just using the SDK. 
        self.model = QuotaOpenAIModel(
            model_id=SONNET_LITELLM_MODEL_ID,
            client_args={
                "api_key": litellm_info.api_key,
                "base_url": litellm_info.api_endpoint,
                "timeout": 30
            }
        )

        messages: list[StrandsMessage] = [
            {"role": item.role, "content": [{"text": item.text}]}
            for item in history if item.text
        ]
        self.agent = Agent(model=self.model, tools=[calculator], messages=messages)

    def invoke(self, request: AgenticRequest) -> AgenticResponse:
        """Invoke the Strands agent synchronously."""
        
        text_content = request.message.get_text_content()
        result = self.agent(text_content.text)
        
        response_message = Message(
            role="assistant",
            content=[TextContent(text=str(result))]
        )
        
        return AgenticResponse(
            message=response_message,
            session_id=request.session_id,
            metadata={"agent_type": "strands_agentic_chat"}
        )

    async def invoke_stream(self, request: AgenticRequest) -> AsyncGenerator[StreamEvent, None]:
        """Invoke the Strands agent with streaming support using async iterator."""        
        converter = StrandsStreamingConverter(request.session_id)
        text_content = request.message.get_text_content()
        
        try:
            async with aclosing(self.agent.stream_async(text_content.text)) as stream:
                async for event in stream:
                    # Convert Strands event to platform StreamEvents (can be multiple)
                    platform_events = converter.convert_chunks_to_events(event)
                    
                    # Yield each event
                    for platform_event in platform_events:
                        yield platform_event

        except (QuotaExceeded, QuotaUnavailable, BudgetExceeded, BudgetUnavailable) as error:
            metadata = {"status_code": error.status_code}
            if isinstance(error, (QuotaExceeded, BudgetExceeded)):
                metadata["retry_after"] = error.retry_after
            yield ErrorEvent(session_id=request.session_id, error=error.detail, metadata=metadata)
        except Exception as e:
            logger.error("Chat streaming failed", extra={"error_type": type(e).__name__})
            error_event = ErrorEvent(
                session_id=request.session_id,
                error="Chat streaming failed"
            )
            yield error_event
               