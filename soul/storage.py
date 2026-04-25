from __future__ import annotations
from pathlib import Path
from uuid import UUID

from .memory.persona import PersonaMemory
from .memory.conversation import ConversationMemory


class SessionStorage:
    """Tiny JSON persistence for one named session (a character + its history)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def persona_path(self) -> Path:
        return self.root / "persona.json"

    @property
    def conversation_path(self) -> Path:
        return self.root / "conversation.json"

    def save_persona(self, persona: PersonaMemory) -> None:
        self.persona_path.write_text(persona.model_dump_json(indent=2))

    def load_persona(self) -> PersonaMemory | None:
        if not self.persona_path.exists():
            return None
        return PersonaMemory.model_validate_json(self.persona_path.read_text())

    def save_conversation(self, convo: ConversationMemory) -> None:
        self.conversation_path.write_text(convo.model_dump_json(indent=2))

    def load_conversation(self, persona_id: UUID) -> ConversationMemory:
        if not self.conversation_path.exists():
            return ConversationMemory(persona_id=persona_id)
        return ConversationMemory.model_validate_json(self.conversation_path.read_text())

    def wipe(self) -> None:
        for p in (self.persona_path, self.conversation_path):
            if p.exists():
                p.unlink()
