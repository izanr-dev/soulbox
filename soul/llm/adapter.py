from __future__ import annotations
from enum import Enum
from typing import Iterator, Protocol, runtime_checkable


class LLMBackend(str, Enum):
    GEMINI = "gemini"
    DEEPSEEK = "deepseek"
    GEMMA_MLX = "gemma_mlx"


Message = dict  # {"role": "user"|"assistant", "content": str}


@runtime_checkable
class LLMAdapter(Protocol):
    backend: LLMBackend

    def complete(self, system: str, messages: list[Message], max_tokens: int = 512) -> str: ...
    def stream(self, system: str, messages: list[Message], max_tokens: int = 512) -> Iterator[str]: ...
