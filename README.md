# llm_gateway

A lightweight, provider-agnostic LLM client factory for Python.  
Configure providers in `models.yaml`, secrets in `.env` — swap models and providers without touching app code.

---

## Install dependencies

```bash
pip install -r requirements.txt
```

---

## Project layout

```
your_project/
├── llm_gateway/        ← this package
├── models.yaml         ← provider + model config (safe to commit)
├── .env                ← secrets (never commit)
├── example_app.py      ← starting point
└── architecture.html   ← interactive architecture diagram
```

---

## 1. Define your providers in `models.yaml`

```yaml
arch_1:
  chat:
    - provider: ollama
      model: llama3.2
      base_url_env: OLLAMA_CLOUD_URL   # env var NAME, not the value
      api_key_env: OLLAMA_API_KEY
  embed:
    - provider: ollama
      model: nomic-embed-text
      base_url_env: OLLAMA_EMBED_URL   # no api_key_env = no auth

arch_2:
  chat:
    - provider: anthropic
      model: claude-haiku-4-5-20251001
      api_key_env: ANTHROPIC_API_KEY
    - provider: openai                 # index=1 fallback
      model: gpt-4o-mini
      api_key_env: OPENAI_API_KEY
  embed:
    - provider: openai
      model: text-embedding-3-small
      api_key_env: OPENAI_API_KEY
```

Secrets stay in `.env`. `models.yaml` only holds env var **names** — safe to commit.

---

## 2. Set your `.env`

```dotenv
ACTIVE_ARCH=arch_1

OLLAMA_CLOUD_URL=https://your-cloud-url
OLLAMA_API_KEY=your-key
OLLAMA_EMBED_URL=http://localhost:11434

ANTHROPIC_API_KEY=your-key
OPENAI_API_KEY=your-key
```

Copy `.env.example` to `.env` and fill it in.

---

## 3. Use it

```python
import asyncio
from llm_gateway import LLMFactory, ChatRequest, EmbedRequest, Message, load_env, load_arch

async def main():
    # Load config — fully typed, IDE shows every attribute
    env  = load_env(required=["ACTIVE_ARCH"])
    arch = load_arch("models.yaml", arch=env["ACTIVE_ARCH"])

    # Build factory — no manual client construction
    factory = LLMFactory.from_arch(arch)

    # Chat — provider and model come from yaml
    chat_cfg = arch.chat[0]               # ProviderConfig
    provider = factory.get(chat_cfg.provider)

    response = await provider.chat(ChatRequest(
        model=chat_cfg.model,
        messages=[Message(role="user", content="Hello!")],
    ))
    print(response.content)

    # Streaming
    async for chunk in provider.stream(ChatRequest(
        model=chat_cfg.model,
        messages=[Message(role="user", content="Count to 5.")],
    )):
        print(chunk.delta, end="", flush=True)

    # Embeddings
    embed_cfg = arch.embed[0]
    embedder  = factory.get(embed_cfg.provider)
    result = await embedder.embed(EmbedRequest(
        model=embed_cfg.model,
        inputs=["Hello world"],
    ))
    print(f"dim={len(result.embeddings[0])}")

asyncio.run(main())
```

---

## Switching providers

**At runtime** — change `ACTIVE_ARCH` in `.env`:
```dotenv
ACTIVE_ARCH=arch_2   # now uses Anthropic
```

**In code** — pick a different arch or index:
```python
arch = load_arch("models.yaml", "arch_2")   # different arch entirely
# or
fallback = factory.get(arch.chat[1].provider)  # second entry in same arch
```

No app code changes. Provider, model, URL, and key all come from the yaml.

---

## ProviderConfig attributes (full IDE visibility)

```python
cfg = arch.chat[0]

cfg.provider      # "ollama" | "anthropic" | "openai"
cfg.model         # "llama3.2"
cfg.base_url      # "https://your-cloud-url"  (resolved from base_url_env)
cfg.api_key       # "sk-..."                  (resolved from api_key_env)
cfg.base_url_env  # "OLLAMA_CLOUD_URL"        (the env var name — useful for debugging)
cfg.api_key_env   # "OLLAMA_API_KEY"
```

---

## Bring your own provider

```python
from llm_gateway import LLMProvider
from llm_gateway.types import ChatRequest, ChatResponse, EmbedRequest, EmbedResponse

class MyAdapter(LLMProvider):
    async def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(content="...", model="mine", input_tokens=0, output_tokens=0)

    async def embed(self, request: EmbedRequest) -> EmbedResponse:
        return EmbedResponse(embeddings=[[0.1, 0.2]], model="mine", input_tokens=0)

# Register manually, then use alongside yaml-loaded providers
factory = LLMFactory.from_arch(arch)
factory.register("my-llm", MyAdapter())
provider = factory.get("my-llm")
```

---

## Environment variables

| Variable | Used for |
|---|---|
| `ACTIVE_ARCH` | Which arch to load from `models.yaml` |
| `OLLAMA_CLOUD_URL` | Ollama cloud base URL (chat) |
| `OLLAMA_API_KEY` | Ollama cloud Bearer token |
| `OLLAMA_EMBED_URL` | Ollama local URL (embeddings) |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `OPENAI_API_KEY` | OpenAI API key |

---

## File reference

```
llm_gateway/
├── config.py             # load_env(), load_arch() — typed ProviderConfig / ArchConfig
├── types.py              # ChatRequest, ChatResponse, EmbedRequest, EmbedResponse, Message, StreamChunk
├── base.py               # LLMProvider ABC
├── factory.py            # LLMFactory — register(), get(), from_arch()
├── middleware.py         # LoggingMiddleware, RetryMiddleware
└── providers/
    ├── ollama.py         # Ollama — dual client (cloud chat + local embed)
    ├── anthropic.py      # Anthropic — chat + streaming
    └── openai.py         # OpenAI — chat, streaming, embeddings
```

---

See `architecture.html` for an interactive diagram of the full runtime flow.
