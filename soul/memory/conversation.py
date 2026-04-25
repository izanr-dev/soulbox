from __future__ import annotations
from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class Turn(BaseModel):
    role: str  # "user" | "assistant"
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)


class ConversationMemory(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    persona_id: UUID
    history: list[Turn] = Field(default_factory=list)
    history_summary: str = ""
    max_turns: int = 40

    def add_turn(self, turn: Turn) -> None:
        self.history.append(turn)

    def needs_compression(self) -> bool:
        return len(self.history) > self.max_turns

    def apply_compression(self, summary: str) -> None:
        existing = self.history_summary.strip()
        self.history_summary = f"{existing}\n{summary}".strip() if existing else summary.strip()
        # Always keep the most recent few turns so threading survives the cut.
        self.history = self.history[-10:]

    def to_messages(self) -> list[dict]:
        """Flatten history into a Gemma-friendly message list.

        Consecutive turns from the same role (common when the user sent multiple
        messages while the character was asleep/busy) are joined with blank lines
        — Gemma's chat template rejects repeated roles.
        """
        out: list[dict] = []
        for t in self.history:
            if out and out[-1]["role"] == t.role:
                out[-1]["content"] += "\n\n" + t.content
            else:
                out.append({"role": t.role, "content": t.content})
        return out
