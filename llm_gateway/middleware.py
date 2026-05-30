import asyncio
import logging
import time
from typing import AsyncGenerator

from .base import LLMProvider
from .types import (
    ChatRequest,
    ChatResponse,
    EmbedRequest,
    EmbedResponse,
    StreamChunk,
)

logger = logging.getLogger("llm_gateway")


# --- logging ---

class LoggingMiddleware(LLMProvider):
    """logs every request and records how long it took + token usage."""

    def __init__(self, inner: LLMProvider):
        self._inner = inner

    async def chat(self, request: ChatRequest) -> ChatResponse:
        logger.info("[chat] provider=%s model=%s", type(self._inner).__name__, request.model)
        start = time.perf_counter()
        response = await self._inner.chat(request)
        elapsed = time.perf_counter() - start
        logger.info(
            "[chat] done  model=%s  in=%-5d out=%-5d  %.2fs",
            response.model,
            response.input_tokens,
            response.output_tokens,
            elapsed,
        )
        return response

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamChunk, None]:
        logger.info("[stream] provider=%s model=%s", type(self._inner).__name__, request.model)
        start = time.perf_counter()
        async for chunk in self._inner.stream(request):
            yield chunk
        elapsed = time.perf_counter() - start
        logger.info("[stream] done  %.2fs", elapsed)

    async def embed(self, request: EmbedRequest) -> EmbedResponse:
        logger.info(
            "[embed] provider=%s model=%s  inputs=%d",
            type(self._inner).__name__,
            request.model,
            len(request.inputs),
        )
        start = time.perf_counter()
        response = await self._inner.embed(request)
        elapsed = time.perf_counter() - start
        logger.info("[embed] done  %.2fs", elapsed)
        return response


# --- retry ---

class RetryMiddleware(LLMProvider):
    """retries transient failures with exponential backoff. stack on top of any adapter."""

    def __init__(
        self,
        inner: LLMProvider,
        max_attempts: int = 3,
        base_delay: float = 1.0,
        exceptions: tuple = (Exception,),
    ):
        self._inner = inner
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._exceptions = exceptions

    async def _with_retry(self, coro_factory):
        last_exc = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await coro_factory()
            except self._exceptions as exc:
                last_exc = exc
                if attempt == self._max_attempts:
                    break
                delay = self._base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "[retry] attempt %d/%d failed (%s) — retrying in %.1fs",
                    attempt,
                    self._max_attempts,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
        raise last_exc

    async def chat(self, request: ChatRequest) -> ChatResponse:
        return await self._with_retry(lambda: self._inner.chat(request))

    async def embed(self, request: EmbedRequest) -> EmbedResponse:
        return await self._with_retry(lambda: self._inner.embed(request))

    # streaming isn't retried mid-stream — only the initial call is covered by retry
    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamChunk, None]:
        async for chunk in self._inner.stream(request):
            yield chunk
