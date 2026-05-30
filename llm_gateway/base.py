from abc import ABC, abstractmethod
from typing import AsyncGenerator

from .types import (
    ChatRequest,
    ChatResponse,
    EmbedRequest,
    EmbedResponse,
    StreamChunk,
)


class LLMProvider(ABC):
    # every adapter has to implement chat and embed at minimum.
    # stream has a default fallback so you only override it when the SDK actually supports streaming.

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse: ...

    @abstractmethod
    async def embed(self, request: EmbedRequest) -> EmbedResponse: ...

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamChunk, None]:
        # default: just call chat and yield a single chunk. override this in adapters that can really stream.
        response = await self.chat(request)
        yield StreamChunk(delta=response.content, done=True)

    def _messages_to_dicts(self, request: ChatRequest) -> list[dict]:
        # flattens ChatRequest messages (plus the optional system field) into the plain role/content
        # dicts that most REST APIs expect
        msgs: list[dict] = []
        if request.system:
            msgs.append({"role": "system", "content": request.system})
        msgs.extend({"role": m.role, "content": m.content} for m in request.messages)
        return msgs
