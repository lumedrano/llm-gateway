from __future__ import annotations
from .base import LLMProvider


class LLMFactory:
    def __init__(self):
        self._registry: dict[str, LLMProvider] = {}

    def register(self, name: str, provider: LLMProvider) -> "LLMFactory":
        if not isinstance(provider, LLMProvider):
            raise TypeError(
                f"'{name}' must be an instance of LLMProvider, "
                f"got {type(provider).__name__}."
            )
        self._registry[name] = provider
        return self

    @classmethod
    def from_arch(cls, arch, middleware: bool = True) -> "LLMFactory":
        from .config import ArchConfig, ProviderConfig
        from .middleware import LoggingMiddleware, RetryMiddleware
        from .providers.ollama import OllamaAdapter
        from .providers.anthropic import AnthropicAdapter
        from .providers.openai import OpenAIAdapter

        factory = cls()

        def wrap(p: LLMProvider) -> LLMProvider:
            if not middleware:
                return p
            return RetryMiddleware(LoggingMiddleware(p))

        all_entries: list[tuple[str, ProviderConfig]] = (
            [("chat",  c) for c in arch.chat] +
            [("embed", c) for c in arch.embed]
        )

        registered: set[str] = set()

        # ollama can show up in both chat (cloud) and embed (local) so we handle it together
        ollama_chat  = next((c for r, c in all_entries if c.provider == "ollama" and r == "chat"),  None)
        ollama_embed = next((c for r, c in all_entries if c.provider == "ollama" and r == "embed"), None)

        if ollama_chat or ollama_embed:
            from ollama import AsyncClient as OllamaClient

            def _make_ollama_client(cfg: ProviderConfig) -> OllamaClient:
                headers = (
                    {"Authorization": f"Bearer {cfg.api_key}"}
                    if cfg.api_key else {}
                )
                return OllamaClient(
                    host=cfg.base_url or "http://localhost:11434",
                    headers=headers,
                )

            factory.register("ollama", wrap(OllamaAdapter(
                chat_client  = _make_ollama_client(ollama_chat)  if ollama_chat  else None,
                embed_client = _make_ollama_client(ollama_embed) if ollama_embed else None,
            )))
            registered.add("ollama")

        anthropic_cfg = next(
            (c for _, c in all_entries if c.provider == "anthropic"), None
        )
        if anthropic_cfg and "anthropic" not in registered:
            import anthropic as anthropic_sdk
            factory.register("anthropic", wrap(AnthropicAdapter(
                client=anthropic_sdk.AsyncAnthropic(api_key=anthropic_cfg.api_key)
            )))
            registered.add("anthropic")

        openai_cfg = next(
            (c for _, c in all_entries if c.provider == "openai"), None
        )
        if openai_cfg and "openai" not in registered:
            from openai import AsyncOpenAI
            factory.register("openai", wrap(OpenAIAdapter(
                client=AsyncOpenAI(
                    api_key=openai_cfg.api_key,
                    base_url=openai_cfg.base_url,
                )
            )))
            registered.add("openai")

        # catch anything in models.yaml we don't know how to build
        known = {"ollama", "anthropic", "openai"}
        unknown = {c.provider for _, c in all_entries} - known - registered
        if unknown:
            raise ValueError(
                f"models.yaml references unknown provider(s): {unknown}. "
                f"Register them manually via factory.register() before calling from_arch(), "
                f"or add a built-in adapter for them."
            )

        return factory

    def get(self, name: str) -> LLMProvider:
        if name not in self._registry:
            available = ", ".join(self._registry) or "(none)"
            raise KeyError(
                f"Provider '{name}' is not registered. "
                f"Available providers: {available}"
            )
        return self._registry[name]

    def list_providers(self) -> list[str]:
        return list(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._registry
