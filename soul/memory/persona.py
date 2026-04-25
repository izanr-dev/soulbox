from __future__ import annotations
from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .self_memory import SelfMemory, PersonaMode
from .user_memory import UserMemory


class PersonaMemory(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    self_mem: SelfMemory
    user_mem: UserMemory = Field(default_factory=UserMemory)
    mode: PersonaMode = PersonaMode.CRAFTED
    completeness: float = 0.0
    last_updated: datetime = Field(default_factory=datetime.utcnow)

    def apply_self_delta(self, delta: dict) -> None:
        self.self_mem.apply_delta(delta)
        self.last_updated = datetime.utcnow()

    def apply_user_delta(self, delta: dict) -> None:
        self.user_mem.apply_delta(delta)
        self.last_updated = datetime.utcnow()

    def to_prompt_fragment(self) -> str:
        return (
            "# WHO YOU ARE\n"
            f"{self.self_mem.to_prompt_fragment()}\n\n"
            "# WHO YOU'RE TALKING TO\n"
            f"{self.user_mem.to_prompt_fragment()}"
        )
