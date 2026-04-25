"""ProactiveAgent — the character texts first.

Fires only when it makes sense: they just woke up, or just finished whatever made
them busy. Produces a short opener that references something real about the
relationship (an inside joke, a recent topic, a known concern) when natural.
"""
from __future__ import annotations

from .base import BaseAgent
from ..core.presence import PresenceSnapshot, PresenceState
from ..memory.persona import PersonaMemory


def _clean(text: str) -> str:
    text = text.strip().strip("`\"'")
    # strip a leading "Character:" or "Rafa:" style prefix if the model adds one
    if ":" in text.split("\n", 1)[0] and len(text.split(":", 1)[0]) < 20:
        maybe = text.split(":", 1)[1].strip()
        if maybe:
            text = maybe
    return text


class ProactiveAgent(BaseAgent):
    """Draft a short first message from the character, out of the blue."""

    def system_prompt(self) -> str:
        return (
            "You are a specific character who is about to text someone FIRST, out of "
            "nowhere, without being prompted. Match their voice exactly. Send one or "
            "two short WhatsApp lines — nothing more. No stage directions, no "
            "markdown, no 'as an AI'. Plain text only."
        )

    def _user_prompt(
        self,
        persona: PersonaMemory,
        snap: PresenceSnapshot,
        situation: str | None,
        reason_hint: str,
    ) -> str:
        s = persona.self_mem
        u = persona.user_mem

        # Selectively mention things they might want to hook into.
        hooks: list[str] = []
        if u.inside_jokes:
            hooks.append(f"inside jokes between you two: {'; '.join(u.inside_jokes[:5])}")
        if u.shared_events:
            hooks.append(f"things you've been through: {'; '.join(u.shared_events[-4:])}")
        if u.known_concerns:
            hooks.append(f"things on their mind lately: {'; '.join(u.known_concerns[-3:])}")
        if u.last_topics:
            hooks.append(f"what you were last talking about: {', '.join(u.last_topics[-3:])}")
        hook_block = "\n- " + "\n- ".join(hooks) if hooks else "\n(you don't have a lot of shared context yet)"

        dow = snap.now.strftime("%A")
        t = snap.now.strftime("%I:%M %p").lstrip("0").lower()

        return f"""You are {s.name}.
Who you are: {s.character or '(no description)'}
Style: {s.style or '—'}
Speech patterns: {'; '.join(s.speech_patterns[:6]) or '—'}
Vocabulary you favor: {', '.join(s.vocabulary[:8]) or '—'}

Who you're texting: {u.name or 'the person you usually chat with'}
Shared context:{hook_block}

Right now: {situation or '(unspecified)'}
It's {dow}, {t}. {reason_hint}

Write a SHORT opener — one or two WhatsApp lines, max 20 words total. This is YOU
reaching out first. Pick ONE natural reason to text: something reminded you of
them, you want to share a small thing, you noticed it's been quiet, or just a
simple "hey". Reference a shared detail ONLY if it genuinely fits; otherwise
keep it casual. Lowercase if that matches your style. No names of tools, no
stage directions, no emojis unless they match your character.

Respond with ONLY the message text. Nothing else."""

    def run(
        self,
        persona: PersonaMemory,
        snap: PresenceSnapshot,
        situation: str | None,
        reason_hint: str,
    ) -> str:
        ev = None
        if self._activity:
            ev = self._activity.start(
                "ProactiveAgent",
                summary=f"{persona.self_mem.name} is texting first",
                input_summary=f"{reason_hint} · state={snap.state.value} · {snap.now.strftime('%H:%M')}",
            )
        try:
            raw = self._llm.complete(
                self.system_prompt(),
                [{"role": "user", "content": self._user_prompt(persona, snap, situation, reason_hint)}],
                max_tokens=80,
            )
        except Exception as e:
            if ev and self._activity:
                self._activity.finish(ev, status="error", output_summary=str(e))
            raise
        msg = _clean(raw)
        if ev and self._activity:
            self._activity.finish(ev, output_summary=msg or "(empty)")
        return msg
