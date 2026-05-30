from typing import AsyncGenerator

from ..base import LLMProvider
from ..types import (
    ChatRequest,
    ChatResponse,
    EmbedRequest,
    EmbedResponse,
    StreamChunk,
)


class AnthropicAdapter(LLMProvider):
    def __init__(self, client):
        self._client = client

    async def chat(self, request: ChatRequest) -> ChatResponse:
        # anthropic keeps system separate from messages, so filter it out here
        messages = [
            {"role": m.role, "content": m.content}
            for m in request.messages
            if m.role != "system"
        ]

        kwargs = dict(
            model=request.model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            messages=messages,
        )

        system_content = request.system or next(
            (m.content for m in request.messages if m.role == "system"), None
        )
        if system_content:
            kwargs["system"] = system_content

        response = await self._client.messages.create(**kwargs)

        return ChatResponse(
            content=response.content[0].text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamChunk, None]:
        messages = [
            {"role": m.role, "content": m.content}
            for m in request.messages
            if m.role != "system"
        ]

        kwargs = dict(
            model=request.model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            messages=messages,
        )

        system_content = request.system or next(
            (m.content for m in request.messages if m.role == "system"), None
        )
        if system_content:
            kwargs["system"] = system_content

        async with self._client.messages.stream(**kwargs) as stream_ctx:
            async for text in stream_ctx.text_stream:
                yield StreamChunk(delta=text, done=False)

        yield StreamChunk(delta="", done=True)

    async def embed(self, request: EmbedRequest) -> EmbedResponse:
        raise NotImplementedError(
            "Anthropic does not offer an embeddings API. "
            "Use the Ollama or OpenAI adapter for embeddings."
        )
