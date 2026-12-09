"""
Controller for the Strands Glue/Athena agent.
"""

from contextlib import aclosing

from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.memory_models import Message
from agentic_platform.agent.strands_glue_athena.agent_service import StrandsGlueAthenaAgent


class AgentController:
    """
    Controller for the Strands Glue/Athena agent.
    """
    
    @classmethod
    def chat(cls, request: AgenticRequest) -> AgenticResponse:
        """
        Chat with the Strands Glue/Athena agent.
        
        The goal of this function is to abstract away the Strands specifics from the rest of the system.
        This is important to provide "2-way" compatibility between different frameworks.
        
        Args:
            request: The request containing the user message
            
        Returns:
            An AgenticResponse containing the agent's response
        """
        # Get the latest user text from the request
        user_text = request.latest_user_text
        if not user_text:
            raise ValueError("No user text provided in the request")
        
        # Process the message with the agent service
        response = StrandsGlueAthenaAgent().process_message(user_text, session_id=request.session_id)
        
        # Extract the response text
        response_text = response.get("text", "")
        
        # Ensure response_text is a string
        if not isinstance(response_text, str):
            response_text = str(response_text)
        
        # Create response message
        response_message = Message.from_text("assistant", response_text)
        
        # Return the agent response object to the server
        return AgenticResponse(
            message=response_message,
            session_id=request.session_id
        )
    
    @classmethod
    async def stream_chat(cls, request: AgenticRequest):
        """
        Stream chat with the Strands Glue/Athena agent.
        
        Args:
            request: The request containing the user message
            
        Yields:
            Streaming response chunks
        """
        # Get the latest user text from the request
        user_text = request.latest_user_text
        if not user_text:
            raise ValueError("No user text provided in the request")
        
        # Stream the message with the agent service
        # The agent service now returns properly converted events
        # that match the platform's standard format
        async with aclosing(StrandsGlueAthenaAgent().stream_message(user_text, session_id=request.session_id)) as stream:
            async for event in stream:
                yield event
