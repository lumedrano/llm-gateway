from dataclasses import dataclass, field


# --- chat ---

@dataclass
class Message:
    role: str          # "user" | "assistant" | "system"
    content: str


@dataclass
class ChatRequest:
    model: str
    messages: list[Message]
    temperature: float = 0.7
    max_tokens: int = 1024
    system: str | None = None   # shortcut — adapters merge this into messages if the provider needs it


@dataclass
class ChatResponse:
    content: str
    model: str
    input_tokens: int
    output_tokens: int


# --- streaming ---

@dataclass
class StreamChunk:
    delta: str          # the new text coming in
    done: bool = False


# --- embeddings ---

@dataclass
class EmbedRequest:
    model: str
    inputs: list[str]   # always a list, even if it's just one string


@dataclass
class EmbedResponse:
    embeddings: list[list[float]]   # one vector per input
    model: str
    input_tokens: int
