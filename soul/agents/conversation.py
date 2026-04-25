from __future__ import annotations
from typing import Iterator

from .base import BaseAgent
from ..context.builder import ContextBuilder
from ..core.activity import ActivityLog
from ..core.presence import PresenceSnapshot
from ..llm.adapter import LLMAdapter
from ..memory.conversation import Turn


class ConversationAgent(BaseAgent):
    def __init__(
        self,
        llm: LLMAdapter,
        ctx: ContextBuilder,
        activity: ActivityLog | None = None,
    ) -> None:
        super().__init__(llm, activity)
        self._ctx = ctx

    def system_prompt(self) -> str:
        return self._ctx.build_system_prompt()

    def add_user(self, user_message: str, timestamp: datetime | None = None) -> None:
        """Record a user message in conversation history without replying yet."""
        turn = Turn(role="user", content=user_message)
        if timestamp:
            turn.timestamp = timestamp
        self._ctx.conversation.add_turn(turn)

    def stream_reply(
        self,
        presence: PresenceSnapshot | None = None,
        focus_message: str | None = None,
        situation: str | None = None,
        max_tokens: int = 600,
        timestamp: datetime | None = None,
    ) -> Iterator[str]:
        """Generate and stream a reply against the current conversation history.

        Doesn't add the user message — that's `add_user`'s job — but does append
        the assistant turn once streaming completes.
        """
        if focus_message is None:
            for t in reversed(self._ctx.conversation.history):
                if t.role == "user":
                    focus_message = t.content
                    break

        system = self._ctx.build_system_prompt(
            presence=presence, focus_message=focus_message, situation=situation
        )
        messages = self._ctx.conversation.to_messages()

        ev = None
        if self._activity:
            pres_label = presence.state.value if presence else "n/a"
            queued_tail = ""
            # If we're replying to multiple queued user turns, flag it in the log.
            trailing_user = [t for t in reversed(self._ctx.conversation.history) if t.role == "user"]
            queued = []
            for t in self._ctx.conversation.history[::-1]:
                if t.role == "user":
                    queued.append(t.content)
                else:
                    break
            if len(queued) > 1:
                queued_tail = f" · replying to {len(queued)} queued messages"
            ev = self._activity.start(
                "ConversationAgent",
                summary=f"Drafting a reply, in character{queued_tail}",
                input_summary=(focus_message or "")[:160] + f"  ·  presence: {pres_label}",
                metadata={"max_tokens": max_tokens, "queued_inputs": len(queued)},
            )

        buffer: list[str] = []
        status = "ok"
        try:
            for chunk in self._llm.stream(system, messages, max_tokens=max_tokens):
                buffer.append(chunk)
                yield chunk
        except Exception as e:
            status = "error"
            if ev and self._activity:
                self._activity.finish(ev, status="error", output_summary=str(e))
            raise
        finally:
            reply = "".join(buffer).strip()
            turn = Turn(role="assistant", content=reply)
            if timestamp:
                turn.timestamp = timestamp
            self._ctx.conversation.add_turn(turn)
            if ev and self._activity:
                self._activity.finish(
                    ev,
                    status=status,
                    output_summary=reply,
                    metadata={"chars": len(reply)},
                )

    # Backwards-compatible one-shot path: add user + stream reply in one call.
    def stream(
        self,
        user_message: str,
        presence: PresenceSnapshot | None = None,
        max_tokens: int = 600,
    ) -> Iterator[str]:
        self.add_user(user_message)
        yield from self.stream_reply(presence=presence, focus_message=user_message, max_tokens=max_tokens)
