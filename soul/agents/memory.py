from __future__ import annotations

from .base import BaseAgent
from ._json import parse_json
from ..context.builder import ContextBuilder
from ..core.activity import ActivityLog
from ..llm.adapter import LLMAdapter
from ..memory.persona import PersonaMemory


class MemoryAgent(BaseAgent):
    """Distill an exchange into a structured JSON delta, then apply it."""

    def __init__(self, llm: LLMAdapter, activity: ActivityLog | None = None) -> None:
        super().__init__(llm, activity)

    def system_prompt(self) -> str:
        return (
            "You extract durable memories from conversation exchanges. "
            "You output strict JSON. You never include prose outside the JSON object."
        )

    def run(
        self,
        user_turn: str,
        assistant_turn: str,
        ctx: ContextBuilder,
        persona: PersonaMemory,
    ) -> dict:
        prompt = ctx.build_memory_extraction_prompt(user_turn, assistant_turn)

        ev = None
        if self._activity:
            ev = self._activity.start(
                "MemoryAgent",
                summary="Distilling durable facts from the exchange",
                input_summary=f"user: {user_turn[:80]}  ·  reply: {assistant_turn[:80]}",
            )

        try:
            raw = self._llm.complete(
                self.system_prompt(),
                [{"role": "user", "content": prompt}],
                max_tokens=500,
            )
        except Exception as e:
            if ev and self._activity:
                self._activity.finish(ev, status="error", output_summary=str(e))
            raise

        delta = parse_json(raw)

        applied = {"user": {}, "self": {}}
        if isinstance(delta.get("user_updates"), dict):
            persona.apply_user_delta(delta["user_updates"])
            applied["user"] = delta["user_updates"]
        if isinstance(delta.get("self_updates"), dict):
            persona.apply_self_delta(delta["self_updates"])
            applied["self"] = delta["self_updates"]

        if ev and self._activity:
            self._activity.finish(
                ev,
                status="ok",
                output_summary=_summarize_delta(applied),
                metadata={
                    "user_fields": list(applied["user"].keys()),
                    "self_fields": list(applied["self"].keys()),
                },
            )

        return delta


def _summarize_delta(applied: dict) -> str:
    bits: list[str] = []
    u = applied.get("user") or {}
    for key in ("name_set", "traits_add", "shared_events_add", "inside_jokes_add",
                "known_concerns_add", "preferences_set", "last_topics_add"):
        v = u.get(key)
        if not v:
            continue
        label = key.replace("_add", "").replace("_set", "")
        if isinstance(v, list):
            bits.append(f"{label}: {len(v)} new")
        elif isinstance(v, dict):
            bits.append(f"{label}: {list(v.keys())}")
        else:
            bits.append(f"{label}: {v}")
    s = applied.get("self") or {}
    for key in ("interests_add", "dislikes_add", "speech_patterns_add", "vocabulary_add", "backstory_set"):
        v = s.get(key)
        if not v:
            continue
        label = "self." + key.replace("_add", "").replace("_set", "")
        if isinstance(v, list):
            bits.append(f"{label}: {len(v)} new")
        else:
            bits.append(f"{label}: set")
    return "; ".join(bits) if bits else "nothing new worth saving"
