from __future__ import annotations
from enum import Enum

from pydantic import BaseModel, Field


class PersonaMode(str, Enum):
    CRAFTED = "crafted"
    MIRRORED = "mirrored"


_JUNK = {
    "", "[]", "{}", "null", "none", "n/a", "na", "undefined",
    "true", "false", "[", "]", "{", "}",
}


def extend_unique(lst: list[str], new) -> None:
    """Append each cleaned string from `new` to `lst` if not already present."""
    if new is None:
        return
    # Accept a list of strings. Silently drop non-list inputs (bad LLM output).
    if isinstance(new, str) or not hasattr(new, "__iter__"):
        return
    for item in new:
        if item is None:
            continue
        s = str(item).strip().strip("\"'")
        if not s or s.lower() in _JUNK:
            continue
        if s in lst:
            continue
        lst.append(s)


class SelfMemory(BaseModel):
    name: str
    character: str = ""
    style: str = ""
    humor_style: str = ""
    vocabulary: list[str] = Field(default_factory=list)
    speech_patterns: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    backstory: str = ""
    mode: PersonaMode = PersonaMode.CRAFTED

    def to_prompt_fragment(self) -> str:
        parts: list[str] = [f"You are {self.name}."]
        if self.character:
            parts.append(self.character)
        if self.backstory:
            parts.append(f"Backstory: {self.backstory}")
        if self.style:
            parts.append(f"Style: {self.style}")
        if self.humor_style:
            parts.append(f"Humor: {self.humor_style}")
        if self.interests:
            parts.append(f"You love: {', '.join(self.interests)}.")
        if self.dislikes:
            parts.append(f"You dislike: {', '.join(self.dislikes)}.")
        if self.speech_patterns:
            parts.append(f"Speech patterns: {'; '.join(self.speech_patterns)}.")
        if self.vocabulary:
            parts.append(f"Words you favor: {', '.join(self.vocabulary)}.")
        return "\n".join(parts)

    def apply_delta(self, delta: dict) -> None:
        extend_unique(self.interests, delta.get("interests_add"))
        extend_unique(self.dislikes, delta.get("dislikes_add"))
        extend_unique(self.speech_patterns, delta.get("speech_patterns_add"))
        extend_unique(self.vocabulary, delta.get("vocabulary_add"))
        # Only set foundational text fields when they're empty — never overwrite a
        # crafted or mirrored backstory/character from a single chat turn.
        for key in ("character", "style", "humor_style", "backstory"):
            if getattr(self, key):
                continue
            val = delta.get(f"{key}_set")
            if _looks_like_real_content(val):
                setattr(self, key, val.strip())


_NO_CONTENT = {
    "no backstory provided", "backstory not provided", "not provided",
    "not revealed", "unknown", "n/a", "none provided", "tbd",
}


def _looks_like_real_content(val) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    if len(s) < 10:
        return False
    return s.lower().strip(".!? ") not in _NO_CONTENT
