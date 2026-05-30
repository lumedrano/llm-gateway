from typing import AsyncGenerator

from ..base import LLMProvider
from ..types import (
    ChatRequest,
    ChatResponse,
    EmbedRequest,
    EmbedResponse,
    StreamChunk,
)


class OllamaAdapter(LLMProvider):
    def __init__(
        self,
        chat_client=None,   # AsyncClient pointed at your cloud instance
        embed_client=None,  # AsyncClient pointed at localhost
    ):
        if chat_client is None and embed_client is None:
            raise ValueError("Provide at least one of chat_client or embed_client.")

        self._chat_client = chat_client
        self._embed_client = embed_client

    # --- chat (cloud) ---

    async def chat(self, request: ChatRequest) -> ChatResponse:
        if self._chat_client is None:
            raise RuntimeError(
                "OllamaAdapter: chat_client not configured. "
                "Pass a cloud AsyncClient to use chat."
            )

        messages = self._messages_to_dicts(request)

        response = await self._chat_client.chat(
            model=request.model,
            messages=messages,
            options={
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        )

        return ChatResponse(
            content=response.message.content,
            model=request.model,
            # ollama puts token counts here when available
            input_tokens=getattr(response, "prompt_eval_count", 0) or 0,
            output_tokens=getattr(response, "eval_count", 0) or 0,
        )

    # --- streaming (cloud) ---

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamChunk, None]:
        if self._chat_client is None:
            raise RuntimeError(
                "OllamaAdapter: chat_client not configured. "
                "Pass a cloud AsyncClient to use stream."
            )

        messages = self._messages_to_dicts(request)

        async for part in await self._chat_client.chat(
            model=request.model,
            messages=messages,
            stream=True,
            options={
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        ):
            done = part.done or False
            yield StreamChunk(delta=part.message.content or "", done=done)

    # --- embeddings (local) ---

    async def embed(self, request: EmbedRequest) -> EmbedResponse:
        if self._embed_client is None:
            raise RuntimeError(
                "OllamaAdapter: embed_client not configured. "
                "Pass a local AsyncClient to use embed."
            )

        response = await self._embed_client.embed(
            model=request.model,
            input=request.inputs,
        )

        return EmbedResponse(
            embeddings=response.embeddings,
            model=request.model,
            input_tokens=0,  # ollama doesn't report token counts for embeddings
        )
