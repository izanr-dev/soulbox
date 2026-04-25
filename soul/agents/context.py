"""ContextAgent — generates a one-line 'what the character is doing right now'.

Grounds the reply in a concrete micro-setting (a café, the couch, a bus) that fits
the character AND the current time + state. Re-runs only when the situation key
changes (state / busy label / forced-awake) or after a cooldown; not every turn.
"""
from __future__ import annotations

from .base import BaseAgent
from ..core.presence import PresenceSnapshot, PresenceState
from ..memory.self_memory import SelfMemory


def _clean_one_line(s: str) -> str:
    """LLM sometimes returns markdown fences, quotes, multiple lines, etc."""
    s = s.strip().strip("`\"'")
    # take first non-empty line
    for line in s.splitlines():
        line = line.strip().strip("`\"'")
        if line:
            return line
    return ""


class ContextAgent(BaseAgent):
    """Paint a single concrete sentence of what the character is doing now."""

    def system_prompt(self) -> str:
        return (
            "You describe, in one short sentence, exactly what a specific character "
            "is doing right now. Be concrete and grounded: a place, an object, a "
            "small activity that fits both who they are and the time of day. "
            "Answer with ONE line, under 16 words. No prose, no lists, no markdown."
        )

    def _user_prompt(self, self_mem: SelfMemory, snap: PresenceSnapshot) -> str:
        state_line = {
            PresenceState.AWAKE: "They're awake.",
            PresenceState.SLEEPING: "They're asleep.",
            PresenceState.BUSY: f"They're currently {snap.busy_label}.",
        }[snap.state]

        bits = [state_line]
        if snap.is_forced_awake:
            bits.append("They were just dragged out of sleep by a message.")
        elif snap.is_just_woken:
            bits.append("They only woke up a few minutes ago, still groggy.")
        if snap.is_late_night and snap.state is PresenceState.AWAKE and not snap.is_forced_awake:
            bits.append("It's late night and they chose to stay up.")
        if snap.is_weekend:
            bits.append("It's the weekend.")

        dow = snap.now.strftime("%A")
        t = snap.now.strftime("%I:%M %p").lstrip("0").lower()

        interests = ", ".join(self_mem.interests[:6]) or "—"
        dislikes  = ", ".join(self_mem.dislikes[:4])  or "—"

        return f"""Character: {self_mem.name}
Who they are: {self_mem.character or '(no description)'}
Backstory hint: {self_mem.backstory or '(unknown)'}
Things they love: {interests}
Things they dislike: {dislikes}

Right now it is {dow}, {t} local time. {' '.join(bits)}

Describe in ONE short sentence (<= 16 words) what they are physically doing and
where they are at this exact moment. Be specific (a café, the balcony, the kitchen,
under the sheets, a bus home…). Do not name the character. Do not narrate their
emotions. Plain prose only."""

    def run(self, self_mem: SelfMemory, snap: PresenceSnapshot) -> str:
        ev = None
        if self._activity:
            ev = self._activity.start(
                "ContextAgent",
                summary="Picking the character's concrete current situation",
                input_summary=f"state={snap.state.value} · busy={snap.busy_label or '-'} · "
                              f"forced={snap.is_forced_awake} · time={snap.now.strftime('%H:%M')}",
            )
        try:
            raw = self._llm.complete(
                self.system_prompt(),
                [{"role": "user", "content": self._user_prompt(self_mem, snap)}],
                max_tokens=60,
            )
        except Exception as e:
            if ev and self._activity:
                self._activity.finish(ev, status="error", output_summary=str(e))
            raise

        line = _clean_one_line(raw)
        if ev and self._activity:
            self._activity.finish(ev, output_summary=line or "(empty)")
        return line
