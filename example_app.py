import asyncio
from llm_gateway import (
    LLMFactory,
    ChatRequest,
    EmbedRequest,
    Message,
    load_env,
    load_arch,
)


async def main():
    # ── 1. Load config from .env + models.yaml ─────────────────────────────
    env  = load_env(required=["ACTIVE_ARCH"])
    arch = load_arch("models.yaml", arch=env["ACTIVE_ARCH"])

    print(f"Loaded arch: {arch.name}")
    print(f"  chat providers:  {[c.provider for c in arch.chat]}")
    print(f"  embed providers: {[c.provider for c in arch.embed]}\n")

    # ── 2. Build factory ────────────
    factory = LLMFactory.from_arch(arch)

    # ── 3. Chat ────────────────────────────────────────────────────────────
    # provider + model both come from yaml
    chat_cfg = arch.chat[0]          # ProviderConfig
    provider = factory.get(chat_cfg.provider)

    print("── Chat ──")
    response = await provider.chat(ChatRequest(
        model=chat_cfg.model,
        messages=[
            Message(role="system", content="You are a concise assistant."),
            Message(role="user",   content="What is an LLM gateway? One sentence."),
        ],
    ))
    print(response.content)
    print(f"Tokens  in={response.input_tokens}  out={response.output_tokens}\n")

    # ── 4. Streaming ───────────────────────────────────────────────────────
    print("── Stream ──")
    async for chunk in provider.stream(ChatRequest(
        model=chat_cfg.model,
        messages=[Message(role="user", content="Count from 1 to 5, one per line.")],
    )):
        print(chunk.delta, end="", flush=True)
    print("\n")

    # ── 5. Embeddings ──────────────────────────────────────────────────────
    if arch.embed:
        embed_cfg = arch.embed[0]
        embedder  = factory.get(embed_cfg.provider)

        print("── Embeddings ──")
        result = await embedder.embed(EmbedRequest(
            model=embed_cfg.model,
            inputs=["The quick brown fox", "Jumps over the lazy dog"],
        ))
        print(f"Vectors: {len(result.embeddings)}  dim: {len(result.embeddings[0])}\n")

    # ── 6. Switching providers ─────────────────────────────────────────────
    # All providers mentioned in models.yaml are registered automatically.
    # Switch by changing ACTIVE_ARCH in .env — or just pick a different index:
    if len(arch.chat) > 1:
        fallback_cfg = arch.chat[1]
        fallback     = factory.get(fallback_cfg.provider)
        print(f"── Fallback chat via {fallback_cfg.provider} ──")
        r = await fallback.chat(ChatRequest(
            model=fallback_cfg.model,
            messages=[Message(role="user", content="ping")],
            max_tokens=16,
        ))
        print(r.content)


if __name__ == "__main__":
    asyncio.run(main())
