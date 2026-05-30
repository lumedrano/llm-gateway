"""
llm_gateway — a lightweight, provider-agnostic LLM client factory.

Quick start (yaml-driven)
--------------------------
    from llm_gateway import LLMFactory
    from llm_gateway.config import load_env, load_arch

    env     = load_env(required=["ACTIVE_ARCH"])
    arch    = load_arch("models.yaml", arch=env["ACTIVE_ARCH"])
    factory = LLMFactory.from_arch(arch)

    chat_cfg = arch.chat[0]
    provider = factory.get(chat_cfg.provider)

    response = await provider.chat(ChatRequest(
        model=chat_cfg.model,
        messages=[Message(role="user", content="Hello!")],
    ))
    print(response.content)
"""

from .factory import LLMFactory
from .base import LLMProvider
from .types import (
    Message,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    EmbedRequest,
    EmbedResponse,
)
from .middleware import LoggingMiddleware, RetryMiddleware
from .config import load_env, load_arch, list_archs, ProviderConfig, ArchConfig

__all__ = [
    # Core
    "LLMFactory",
    "LLMProvider",
    # Types
    "Message",
    "ChatRequest",
    "ChatResponse",
    "StreamChunk",
    "EmbedRequest",
    "EmbedResponse",
    # Middleware
    "LoggingMiddleware",
    "RetryMiddleware",
    # Config
    "load_env",
    "load_arch",
    "list_archs",
    "ProviderConfig",
    "ArchConfig",
]
