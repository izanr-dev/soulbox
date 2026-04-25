from __future__ import annotations

from .base import BaseAgent
from ._json import parse_json
from .crafting import _as_list, _as_str
from ..memory.parsed_chat import ChatLine, ParsedChat
from ..memory.persona import PersonaMemory
from ..memory.self_memory import PersonaMode, SelfMemory
from ..memory.user_memory import UserMemory


# Keep the transcript slice inside a conservative prompt budget so small
# local models can still hold it and the shared summary at once.
_CHAR_BUDGET = 10_000


class ExtractionAgent(BaseAgent):
    """Turn a real WhatsApp transcript into a populated PersonaMemory (MIRRORED mode)."""

    def system_prompt(self) -> str:
        return (
            "You read real chat transcripts and distill believable character sketches. "
            "Stay faithful to what the transcript shows — never invent facts. "
            "Answer with strict JSON only."
        )

    def _pick_counterpart(self, parsed: ParsedChat, target: str, user_hint: str | None) -> str:
        if user_hint:
            return user_hint
        counts = parsed.counts()
        others = [(name, n) for name, n in counts.items() if name != target]
        if not others:
            return ""
        others.sort(key=lambda kv: -kv[1])
        return others[0][0]

    def _sample_transcript(self, lines: list[ChatLine], budget: int = _CHAR_BUDGET) -> str:
        rendered = [f"{ln.timestamp.date().isoformat()} {ln.sender}: {ln.content}" for ln in lines]
        total = sum(len(r) + 1 for r in rendered)
        if total <= budget:
            return "\n".join(rendered)

        # Evenly sample preserving temporal diversity.
        keep: list[str] = []
        used = 0
        stride = max(1, total // budget)
        acc = 0
        for r in rendered:
            acc += len(r) + 1
            if acc >= stride:
                acc = 0
                if used + len(r) + 1 > budget:
                    break
                keep.append(r)
                used += len(r) + 1
        return "\n".join(keep)

    def _user_prompt(self, target: str, counterpart: str, transcript: str) -> str:
        return f"""You are analyzing a real chat log to build a character sketch for a conversational companion.

CHARACTER TO MIRROR: {target}
THE "USER" (person chatting with the character): {counterpart or "(unknown)"}

Transcript sample (chronological, trimmed):
---
{transcript}
---

Return ONE JSON object with this exact shape:
{{
  "self_mem": {{
    "character": "1-2 sentences on who {target} is in this relationship",
    "style": "how {target} writes — tone, length, punctuation",
    "humor_style": "their humor, or empty string",
    "vocabulary": ["distinctive words/phrases they use, up to 10"],
    "speech_patterns": ["quirks visible in their writing, up to 8"],
    "interests": ["topics they bring up positively, up to 8"],
    "dislikes": ["things they complain about, up to 5"],
    "backstory": "2-3 sentences of backstory you can infer"
  }},
  "user_mem": {{
    "traits": ["facts {target} knows about {counterpart or 'the user'}, up to 10"],
    "shared_events": ["events / plans / trips they went through together, up to 10"],
    "known_concerns": ["worries {counterpart or 'the user'} raised, up to 5"],
    "inside_jokes": ["running jokes or recurring phrases between them, up to 10"],
    "preferences": {{"<real category like favorite_food>": "<specific value>"}}
  }}
}}

Rules:
- Ground every single claim in the transcript. Never invent.
- Keep each list item short (<= 12 words).
- If the transcript reveals nothing about a field, return an empty list / empty string.
- NEVER output placeholder strings: "[]", "null", "value", "category", "string", or empty quotes.
- For "preferences", only include a key/value if the transcript actually reveals a real preference. Never use the literal key "category".
- Output ONLY the JSON object. No prose, no markdown fences."""

    def run(
        self,
        parsed: ParsedChat,
        target: str,
        user_name_hint: str | None = None,
    ) -> PersonaMemory:
        counterpart = self._pick_counterpart(parsed, target, user_name_hint)
        transcript = self._sample_transcript(parsed.lines)

        ev = None
        if self._activity:
            ev = self._activity.start(
                "ExtractionAgent",
                summary=f"Mirroring {target} from the chat history",
                input_summary=f"{len(parsed.lines)} messages · target={target} · counterpart={counterpart}",
                metadata={"transcript_chars": len(transcript)},
            )
        try:
            raw = self._llm.complete(
                self.system_prompt(),
                [{"role": "user", "content": self._user_prompt(target, counterpart, transcript)}],
                max_tokens=1100,
            )
        except Exception as e:
            if ev and self._activity:
                self._activity.finish(ev, status="error", output_summary=str(e))
            raise
        data = parse_json(raw)
        if ev and self._activity:
            u = data.get("user_mem") or {}
            s = data.get("self_mem") or {}
            self._activity.finish(
                ev,
                output_summary=(
                    f"self: {len(s.get('interests') or [])} interests, "
                    f"{len(s.get('speech_patterns') or [])} patterns. "
                    f"user: {len(u.get('traits') or [])} traits, "
                    f"{len(u.get('inside_jokes') or [])} inside jokes, "
                    f"{len(u.get('shared_events') or [])} shared events"
                ),
            )
        self_data = data.get("self_mem") or {}
        user_data = data.get("user_mem") or {}

        self_mem = SelfMemory(
            name=target.strip(),
            character=_as_str(self_data.get("character")),
            style=_as_str(self_data.get("style")),
            humor_style=_as_str(self_data.get("humor_style")),
            vocabulary=_as_list(self_data.get("vocabulary"))[:10],
            speech_patterns=_as_list(self_data.get("speech_patterns"))[:8],
            interests=_as_list(self_data.get("interests"))[:8],
            dislikes=_as_list(self_data.get("dislikes"))[:5],
            backstory=_as_str(self_data.get("backstory")),
            mode=PersonaMode.MIRRORED,
        )

        prefs = user_data.get("preferences")
        pref_dict: dict[str, str] = {}
        if isinstance(prefs, dict):
            for k, v in prefs.items():
                if not k or v is None:
                    continue
                key = str(k).strip().lower()
                if key in {"category", "key", "preference", "value", ""}:
                    continue
                val = str(v).strip()
                if not val or val.lower() in {"value", "null", "none", "n/a"}:
                    continue
                pref_dict[key] = val

        user_mem = UserMemory(
            name=counterpart,
            traits=_as_list(user_data.get("traits"))[:10],
            shared_events=_as_list(user_data.get("shared_events"))[:10],
            known_concerns=_as_list(user_data.get("known_concerns"))[:5],
            inside_jokes=_as_list(user_data.get("inside_jokes"))[:10],
            preferences=pref_dict,
        )

        return PersonaMemory(self_mem=self_mem, user_mem=user_mem, mode=PersonaMode.MIRRORED)
