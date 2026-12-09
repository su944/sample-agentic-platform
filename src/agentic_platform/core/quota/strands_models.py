"""Apply tenant accounting once to each Strands provider call."""

from contextlib import aclosing

from strands.models.bedrock import BedrockModel
from strands.models.openai import OpenAIModel

from agentic_platform.core.budget.ledger import ModelCall
from agentic_platform.core.context.request_context import get_tenant_context
from agentic_platform.core.quota.model_usage import async_accounting


class _AccountedStream:
    async def stream(self, *args, **kwargs):
        async with async_accounting(ModelCall(self.budget_provider, self.config["model_id"])) as usage:
            async with aclosing(super().stream(*args, **kwargs)) as stream:
                async for event in stream:
                    usage.observe(event.get("metadata", {}).get("usage"))
                    yield event


class QuotaOpenAIModel(_AccountedStream, OpenAIModel):
    budget_provider = "litellm"

    def __init__(self, *, client_args=None, **kwargs):
        if get_tenant_context() is not None:
            client_args = {**(client_args or {}), "max_retries": 0}
        super().__init__(client_args=client_args, **kwargs)

    async def structured_output(self, *args, **kwargs):
        # OpenAI structured output calls parse directly, unlike Bedrock
        # structured output which already enters the accounted stream.
        async with async_accounting(ModelCall(self.budget_provider, self.config["model_id"])):
            async with aclosing(super().structured_output(*args, **kwargs)) as stream:
                async for event in stream:
                    yield event


class QuotaBedrockModel(_AccountedStream, BedrockModel):
    budget_provider = "bedrock"
