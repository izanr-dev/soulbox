from __future__ import annotations
import re
from datetime import date

from pydantic import BaseModel, Field

from .self_memory import extend_unique


_NAME_REJECT = re.compile(
    r"(not\s+revealed|unknown|anonymous|n/?a|undisclosed|the\s+user|no\s+name|"
    r"not\s+(given|known|specified)|^none$)",
    re.IGNORECASE,
)


def _looks_like_real_name(candidate) -> bool:
    """A real name: non-empty, 1-3 mostly-letter tokens, no 'not revealed' fluff."""
    if not isinstance(candidate, str):
        return False
    s = candidate.strip().strip("'\"")
    if not s or len(s) > 40:
        return False
    if _NAME_REJECT.search(s):
        return False
    words = s.split()
    if len(words) > 3:
        return False
    # At least one word should be mostly letters.
    letters = sum(c.isalpha() for c in s)
    return letters >= max(2, len(s) // 2)


class KeyDate(BaseModel):
    label: str
    date: date
    recurs_yearly: bool = True


class UserMemory(BaseModel):
    name: str = ""
    traits: list[str] = Field(default_factory=list)
    key_dates: list[KeyDate] = Field(default_factory=list)
    shared_events: list[str] = Field(default_factory=list)
    known_concerns: list[str] = Field(default_factory=list)
    preferences: dict[str, str] = Field(default_factory=dict)
    inside_jokes: list[str] = Field(default_factory=list)
    last_topics: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not (
            self.name
            or self.traits
            or self.shared_events
            or self.preferences
            or self.inside_jokes
            or self.known_concerns
        )

    def to_prompt_fragment(self) -> str:
        if self.is_empty():
            return "You haven't met this person yet. Be curious. Ask their name when it feels natural."
        parts: list[str] = []
        if self.name:
            parts.append(f"The person you're talking to is {self.name}.")
        if self.traits:
            parts.append(f"What you know about them: {'; '.join(self.traits)}.")
        if self.preferences:
            prefs = "; ".join(f"{k}: {v}" for k, v in self.preferences.items())
            parts.append(f"Their preferences: {prefs}.")
        if self.inside_jokes:
            parts.append(f"Inside jokes between you two: {'; '.join(self.inside_jokes)}.")
        if self.shared_events:
            parts.append(f"Things you've been through together: {'; '.join(self.shared_events[-6:])}.")
        if self.known_concerns:
            parts.append(f"What's on their mind lately: {'; '.join(self.known_concerns[-4:])}.")
        if self.last_topics:
            parts.append(f"Recent topics: {', '.join(self.last_topics[-5:])}.")
        return "\n".join(parts)

    def apply_delta(self, delta: dict) -> None:
        name = delta.get("name_set")
        if _looks_like_real_name(name):
            self.name = str(name).strip()
        extend_unique(self.traits, delta.get("traits_add"))
        extend_unique(self.shared_events, delta.get("shared_events_add"))
        extend_unique(self.known_concerns, delta.get("known_concerns_add"))
        extend_unique(self.inside_jokes, delta.get("inside_jokes_add"))
        extend_unique(self.last_topics, delta.get("last_topics_add"))
        prefs = delta.get("preferences_set")
        if isinstance(prefs, dict):
            for k, v in prefs.items():
                if not k or v is None:
                    continue
                key = str(k).strip().lower()
                # Reject placeholder keys the LLM sometimes echoes from the schema.
                if key in {"category", "key", "preference", "value", ""}:
                    continue
                val = str(v).strip()
                if not val or val.lower() in {"value", "null", "none", "n/a"}:
                    continue
                self.preferences[key] = val
