from __future__ import annotations

from .base import BaseAgent
from ._json import parse_json
from ..memory.self_memory import PersonaMode, SelfMemory


def _as_str(value, default: str = "") -> str:
    if isinstance(value, str):
        return value.strip()
    return default


def _as_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if item is None:
            continue
        s = str(item).strip()
        if s:
            out.append(s)
    return out


class CraftingAgent(BaseAgent):
    """Turn a one-line seed into a fleshed-out SelfMemory."""

    def system_prompt(self) -> str:
        return (
            "You design vivid, believable fictional characters for a chat companion. "
            "You answer with strict JSON only — no prose, no markdown fences."
        )

    def _user_prompt(self, name: str, seed: str) -> str:
        return f"""Design a character named "{name}".

Seed idea (may be a phrase or a few sentences):
"{seed.strip() or 'no seed — invent a grounded, specific person'}"

Return ONE JSON object with this exact shape:
{{
  "character": "1-2 sentence description of who {name} is right now (role, vibe)",
  "style": "how they write — pace, tone, punctuation habits",
  "humor_style": "their humor, or empty string",
  "vocabulary": ["up to 8 distinctive words or phrases they favor"],
  "speech_patterns": ["up to 6 quirks: 'uses lowercase', 'double texts', 'asks questions back'"],
  "interests": ["up to 6 things they genuinely care about"],
  "dislikes": ["up to 4 things that annoy them"],
  "backstory": "2-3 sentences of grounded backstory — give them a past"
}}

Rules:
- Keep every list item short (<= 10 words).
- Make it specific and human — no clichés.
- Output ONLY the JSON object."""

    def run(self, name: str, seed: str) -> SelfMemory:
        ev = None
        if self._activity:
            ev = self._activity.start(
                "CraftingAgent",
                summary=f"Designing the character '{name}' from scratch",
                input_summary=f"name={name}  ·  seed={seed[:120]}",
            )
        try:
            raw = self._llm.complete(
                self.system_prompt(),
                [{"role": "user", "content": self._user_prompt(name, seed)}],
                max_tokens=700,
            )
        except Exception as e:
            if ev and self._activity:
                self._activity.finish(ev, status="error", output_summary=str(e))
            raise
        data = parse_json(raw)
        if ev and self._activity:
            self._activity.finish(
                ev,
                output_summary=f"character sketch ready · {len(data.get('interests') or [])} interests, "
                               f"{len(data.get('speech_patterns') or [])} speech patterns",
                metadata={"fields": list(data.keys())},
            )
        return SelfMemory(
            name=name.strip(),
            character=_as_str(data.get("character")),
            style=_as_str(data.get("style")),
            humor_style=_as_str(data.get("humor_style")),
            vocabulary=_as_list(data.get("vocabulary"))[:8],
            speech_patterns=_as_list(data.get("speech_patterns"))[:6],
            interests=_as_list(data.get("interests"))[:6],
            dislikes=_as_list(data.get("dislikes"))[:4],
            backstory=_as_str(data.get("backstory")),
            mode=PersonaMode.CRAFTED,
        )
