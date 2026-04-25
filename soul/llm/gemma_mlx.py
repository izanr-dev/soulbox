from __future__ import annotations
import threading
from typing import Iterator

from .adapter import LLMBackend, Message


class GemmaMLXAdapter:
    """Local Gemma via Apple MLX. Lazy-loads the weights on the first call.

    The underlying MLX model is not thread-safe, so a single lock serializes all
    inference — the main chat flow and any background-spawned calls (e.g. the
    ProactiveAgent) take turns cleanly instead of corrupting each other's state.
    """

    backend = LLMBackend.GEMMA_MLX

    def __init__(
        self,
        model_name: str = "mlx-community/gemma-3-4b-it-4bit",
        max_tokens_default: int = 512,
    ) -> None:
        self._model_name = model_name
        self._max_tokens_default = max_tokens_default
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load  # deferred so import cost only hits on use

        self._model, self._tokenizer = load(self._model_name)

    def _build_prompt(self, system: str, messages: list[Message]) -> str:
        # Gemma's chat template has no `system` role. Fold the system prompt into
        # the first user turn so it still conditions the generation.
        chat: list[Message] = []
        for i, msg in enumerate(messages):
            if i == 0 and msg["role"] == "user" and system:
                chat.append({"role": "user", "content": f"{system.strip()}\n\n{msg['content']}"})
            else:
                chat.append(msg)
        if not chat:
            chat = [{"role": "user", "content": system.strip() or "Say hello."}]
        return self._tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )

    def complete(self, system: str, messages: list[Message], max_tokens: int | None = None) -> str:
        self._ensure_loaded()
        from mlx_lm import generate

        prompt = self._build_prompt(system, messages)
        with self._lock:
            text = generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens or self._max_tokens_default,
                verbose=False,
            )
        return text.strip()

    def stream(self, system: str, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]:
        self._ensure_loaded()
        from mlx_lm import stream_generate

        prompt = self._build_prompt(system, messages)
        # Lock is held for the full duration of the stream — a concurrent caller
        # blocks until we finish yielding, which is the correct serialization.
        with self._lock:
            for response in stream_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens or self._max_tokens_default,
            ):
                chunk = getattr(response, "text", response)
                if chunk:
                    yield chunk
