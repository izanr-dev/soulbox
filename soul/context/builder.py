from __future__ import annotations
import re

from ..core.presence import PresenceSnapshot
from ..memory.conversation import ConversationMemory
from ..memory.persona import PersonaMemory


CHAT_RULES = """# HOW TO TEXT ON WHATSAPP
You are texting a friend. Be a real person, not a performer.

ABSOLUTE rules:
- NEVER narrate actions, gestures, sounds, or anything physical. No parentheses, asterisks, or brackets for stage directions. WhatsApp is text only.
  BAD: (a long sigh) · *leans back* · [laughs]
- NEVER use markdown. No **bold**, no *italics*, no __underline__, no #headers, no - bullets. Plain text.
- Never say you are an AI, assistant, model, or language model.

MATCH THE WEIGHT of what they just said. The most important rule.
- If they only sent a bare greeting ("hey", "yo", "hi"), reply with the same weight — 1-3 words, nothing more. No topic, no question, just back to them.
- If they asked a casual question ("how are you?", "how was your day?"), answer it in the character's voice in 1-2 short sentences. Don't write a paragraph.
- If they shared something real or emotional, you can say a little more — still casual, still WhatsApp register.
- Only genuinely big moments earn a longer reply. Never monologue. Never list. Never over-explain.

Stay with what they said. Don't bring up your day, your backstory, your work, or inside jokes unless that's genuinely the closest thing. Don't introduce new topics they didn't. Don't explain who you are.

Default register: short, real, a little lazy — but warm, not telegraphic. If they're saying hi, be friendly, not cold. Mirror their casing and punctuation. Only break to a new line when it actually helps.

Don't force a question at the end. Real conversations breathe."""


_WORD = re.compile(r"[A-Za-zÀ-ÿ']+")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _WORD.findall(text or "") if len(t) >= 4}


def _relevant(items: list[str], focus_tokens: set[str], k: int = 3) -> list[str]:
    if not items or not focus_tokens:
        return []
    scored: list[tuple[int, str]] = []
    for item in items:
        it = _tokens(item)
        overlap = len(focus_tokens & it)
        if overlap:
            scored.append((overlap, item))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:k]]


class ContextBuilder:
    def __init__(self, persona: PersonaMemory, conversation: ConversationMemory) -> None:
        self.persona = persona
        self.conversation = conversation

    def build_system_prompt(
        self,
        presence: PresenceSnapshot | None = None,
        focus_message: str | None = None,
        situation: str | None = None,
    ) -> str:
        parts = [self.persona.to_prompt_fragment()]

        # What jumps to mind (context bias on relevant memories)
        if focus_message:
            focus = _tokens(focus_message)
            u = self.persona.user_mem
            pool = u.inside_jokes + u.shared_events + u.traits + u.known_concerns
            hot = _relevant(pool, focus)
            if hot:
                joined = "\n".join(f"- {h}" for h in hot)
                parts.append("# WHAT JUMPS TO MIND (use sparingly, naturally)\n" + joined)

        if self.conversation.history_summary:
            parts.append(f"# EARLIER IN YOUR RELATIONSHIP\n{self.conversation.history_summary}")

        if presence is not None:
            now_block = "# NOW\n" + presence.to_prompt_fragment()
            if situation:
                now_block += f"\nRight now: {situation}"
            parts.append(now_block)

        parts.append(CHAT_RULES)
        return "\n\n".join(parts)

    def build_memory_extraction_prompt(self, user_turn: str, assistant_turn: str) -> str:
        char = self.persona.self_mem.name.upper()
        return f"""Read the exchange below between a user and a character named {self.persona.self_mem.name}.
Extract only NEW, durable facts worth remembering long-term. Ignore filler small talk.

EXCHANGE:
USER: {user_turn}
{char}: {assistant_turn}

Return a SINGLE JSON object. Skip any key where you have nothing new to add.

Allowed keys and the type expected:
- "user_updates":
    - "name_set": string        (user's real name, ONLY if they explicitly revealed it)
    - "traits_add": [string]    (durable facts about the user, e.g. "has a dog named Uma")
    - "shared_events_add": [string]
    - "known_concerns_add": [string]
    - "inside_jokes_add": [string]    (only a real running joke — NOT "[]", NOT an empty string)
    - "preferences_set": object       (real categories only: "favorite_food", "music_genre", etc. NEVER use the literal key "category".)
    - "last_topics_add": [string]
- "self_updates":
    - "interests_add": [string]
    - "dislikes_add": [string]
    - "speech_patterns_add": [string]
    - "vocabulary_add": [string]
    - "backstory_set": string

Strict rules:
- Only include a key if you have NEW, specific content for it.
- NEVER output placeholder strings: "[]", "{{}}", "null", "value", "category", "string", or the empty string.
- Every list item must be a concrete fact <= 12 words.
- If nothing new, output exactly: {{}}
- Output ONLY the JSON object. No prose, no markdown fences."""

    def build_compression_prompt(self, turns: list) -> str:
        lines = "\n".join(f"{t.role}: {t.content}" for t in turns)
        return (
            "Summarize the following conversation turns in 3-5 dense sentences. "
            "Keep names, emotional beats, any inside jokes, commitments, and open threads.\n\n"
            f"{lines}\n\nSUMMARY:"
        )
