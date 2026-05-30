from typing import AsyncGenerator

from ..base import LLMProvider
from ..types import (
    ChatRequest,
    ChatResponse,
    EmbedRequest,
    EmbedResponse,
    StreamChunk,
)


class OpenAIAdapter(LLMProvider):
    def __init__(self, client):
        self._client = client

    async def chat(self, request: ChatRequest) -> ChatResponse:
        messages = self._messages_to_dicts(request)

        response = await self._client.chat.completions.create(
            model=request.model,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        return ChatResponse(
            content=response.choices[0].message.content or "",
            model=response.model,
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamChunk, None]:
        messages = self._messages_to_dicts(request)

        async with await self._client.chat.completions.create(
            model=request.model,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=True,
        ) as stream_ctx:
            async for chunk in stream_ctx:
                delta = chunk.choices[0].delta.content or ""
                done = chunk.choices[0].finish_reason is not None
                yield StreamChunk(delta=delta, done=done)

    async def embed(self, request: EmbedRequest) -> EmbedResponse:
        response = await self._client.embeddings.create(
            model=request.model,
            input=request.inputs,
        )

        embeddings = [item.embedding for item in response.data]

        return EmbedResponse(
            embeddings=embeddings,
            model=response.model,
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
        )
