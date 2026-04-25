from __future__ import annotations

from ..core.activity import ActivityLog
from ..llm.adapter import LLMAdapter, Message


class BaseAgent:
    def __init__(self, llm: LLMAdapter, activity: ActivityLog | None = None) -> None:
        self._llm = llm
        self._activity = activity

    def system_prompt(self) -> str:
        raise NotImplementedError

    def _call(
        self,
        messages: list[Message],
        system: str | None = None,
        max_tokens: int = 512,
    ) -> str:
        return self._llm.complete(system or self.system_prompt(), messages, max_tokens=max_tokens)
