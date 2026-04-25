from __future__ import annotations
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterator

from ..agents.context import ContextAgent
from ..agents.conversation import ConversationAgent
from ..agents.memory import MemoryAgent
from ..agents.proactive import ProactiveAgent
from ..context.builder import ContextBuilder
from ..llm.adapter import LLMAdapter
from ..memory.conversation import ConversationMemory, Turn
from ..memory.persona import PersonaMemory
from ..storage import SessionStorage
from .activity import ActivityLog
from .presence import PresenceEngine, PresenceSnapshot, PresenceState


# How long a forced-wake lasts before the character drifts back to sleep.
FORCED_WAKE_MIN = 30
# How long after the last assistant reply we still count as an "engaged" chat.
ENGAGED_WINDOW_SEC = 300
# How long a generated "situation" stays fresh before we ask the ContextAgent again.
SITUATION_TTL_MIN = 45
# Minimum character-time gap between two proactive ("text first") messages.
PROACTIVE_COOLDOWN_MIN = 120
# Probability a valid state-transition actually becomes a proactive message — we
# don't want the character pinging you every single time they wake up.
PROACTIVE_FIRE_PROB = 0.6
# Don't text first if the conversation was active more recently than this.
RECENT_CHAT_CUTOFF_MIN = 60


@dataclass
class PendingReply:
    scheduled_at: datetime
    reason: str               # sleeping | busy | engaged | engaged_pause | delayed
    force_requested: bool = False
    queued_count: int = 1

    def is_ready(self, now: datetime) -> bool:
        return self.force_requested or now >= self.scheduled_at

    def to_dict(self) -> dict:
        return {
            "scheduled_at": self.scheduled_at.isoformat(),
            "reason": self.reason,
            "force_requested": self.force_requested,
            "queued_count": self.queued_count,
        }


class Platform:
    """LLM + memory + agents + presence + activity + reply scheduling."""

    def __init__(
        self,
        llm: LLMAdapter,
        persona: PersonaMemory,
        conversation: ConversationMemory,
        storage: SessionStorage | None = None,
        activity: ActivityLog | None = None,
    ) -> None:
        self._llm = llm
        self._persona = persona
        self._conversation = conversation
        self._ctx = ContextBuilder(persona, conversation)
        self._storage = storage
        self._activity = activity or ActivityLog()

        self._presence = PresenceEngine(persona.id)
        self._forced_wake_until: datetime | None = None
        self._time_offset: timedelta = timedelta(0)

        self._pending: PendingReply | None = None
        self._last_assistant_reply_at: datetime | None = None

        # Situation cache — a one-line description of what the character is doing
        # right now, regenerated only when the context key changes or goes stale.
        self._situation: str | None = None
        self._situation_key: tuple | None = None
        self._situation_at: datetime | None = None

        self._conv_agent = ConversationAgent(llm, self._ctx, activity=self._activity)
        self._memory_agent = MemoryAgent(llm, activity=self._activity)
        self._context_agent = ContextAgent(llm, activity=self._activity)
        self._proactive_agent = ProactiveAgent(llm, activity=self._activity)

        # Proactive-message machinery.
        self._last_presence_state: PresenceState | None = None
        self._last_proactive_at: datetime | None = None
        self._proactive_thread: threading.Thread | None = None
        self._mutation_lock = threading.Lock()  # guards conversation writes

    # ---------- clock / time skipping ----------
    def _now(self) -> datetime:
        return datetime.now() + self._time_offset

    def skip_time(self, hours: float) -> datetime:
        old_now = self._now()
        self._time_offset += timedelta(hours=hours)
        new_now = self._now()
        self._activity.start(
            "Clock",
            summary=f"Skipped {hours:+.1f} h for debugging",
            input_summary=f"offset now {self._time_offset.total_seconds()/3600:+.1f} h",
        )
        # Walk through state transitions that occurred during the skipped
        # window so proactive "text first" messages still fire.
        self._check_skipped_transitions(old_now, new_now)
        return new_now

    def _check_skipped_transitions(
        self, old_now: datetime, new_now: datetime
    ) -> None:
        """Walk key timepoints (wake, busy-end, etc.) inside the skipped window
        so the character "catches up" with the time the user fast-forwarded.

        Unlike the live polling path (which uses random gates so the character
        doesn't ping on every single wake), a manual skip is an explicit user
        request to advance time — so we deterministically fire ONE proactive at
        the most recent SLEEPING/BUSY → AWAKE transition. Cooldown and the random
        gate are bypassed; the "asleep / has pending / just talked" gates still
        apply because they reflect real state, not noise control.
        """
        timepoints: list[datetime] = []
        day = old_now.date()
        end_day = new_now.date()
        while day <= end_day:
            for item in self._presence.schedule_for(day):
                t = datetime.fromisoformat(item["at"])
                if old_now < t <= new_now:
                    timepoints.append(t)
                until = item.get("until")
                if until:
                    t2 = datetime.fromisoformat(until)
                    if old_now < t2 <= new_now:
                        timepoints.append(t2)
            day += timedelta(days=1)

        if not timepoints:
            return

        # Walk transitions, tracking presence state ourselves and remembering
        # the latest "became available" moment.
        last_available: tuple[PresenceSnapshot, PresenceState] | None = None
        for t in sorted(set(timepoints)):
            snap = self._presence.snapshot(t, self._forced_wake_until)
            prev = self._last_presence_state
            self._last_presence_state = snap.state
            if prev is None:
                continue
            became_available = (
                prev in (PresenceState.SLEEPING, PresenceState.BUSY)
                and snap.state is PresenceState.AWAKE
            )
            if became_available:
                last_available = (snap, prev)

        # Always reflect the new state in the cached situation line, even if
        # we don't end up texting (e.g. they ended the skip asleep).
        final_snap = self._presence.snapshot(new_now, self._forced_wake_until)
        self._situation = None
        self._maybe_refresh_situation(final_snap)

        if last_available is None:
            return  # the skip didn't cross any wake/busy-end boundary

        snap, prev = last_available

        # Respect real-state gates — but skip the random/cooldown noise control.
        if snap.is_forced_awake:
            return
        if self._pending is not None:
            return
        if self._proactive_thread is not None and self._proactive_thread.is_alive():
            return
        if self._conversation.history:
            last = self._conversation.history[-1]
            age = (snap.now - last.timestamp).total_seconds()
            if age < RECENT_CHAT_CUTOFF_MIN * 60:
                return

        reason_hint = (
            "you just woke up." if prev is PresenceState.SLEEPING
            else f"you just finished {getattr(prev, 'value', 'being busy')} — free now."
        )
        self._spawn_proactive(snap, reason_hint, is_skip=True)

    def reset_time(self) -> datetime:
        self._time_offset = timedelta(0)
        return self._now()

    # ---------- introspection ----------
    @property
    def persona(self) -> PersonaMemory: return self._persona
    @property
    def conversation(self) -> ConversationMemory: return self._conversation
    @property
    def activity(self) -> ActivityLog: return self._activity
    @property
    def pending(self) -> PendingReply | None: return self._pending
    @property
    def situation(self) -> str | None: return self._situation

    def effective_situation(self, snap: PresenceSnapshot) -> str | None:
        """Return the current situation, factoring in the presence state.
        Sleeping / busy have obvious answers that don't need an LLM call."""
        if snap.state is PresenceState.SLEEPING:
            return "Asleep"
        if snap.state is PresenceState.BUSY:
            return snap.busy_label.capitalize() if snap.busy_label else "Busy"
        if snap.is_forced_awake:
            hrs = snap.hours_slept
            return f"Woken up after only {hrs:.0f}h of sleep — groggy"
        return self._situation

    def presence_snapshot(self) -> PresenceSnapshot:
        return self._presence.snapshot(self._now(), self._forced_wake_until)

    # ---------- proactive first-messages ----------
    def maybe_proactive(self, snap: PresenceSnapshot, is_skip: bool = False) -> None:
        """Check for a state transition and fire a proactive message in the
        background if the moment is right. Safe to call from request handlers
        — returns immediately, never blocks the caller."""
        prev = self._last_presence_state
        self._last_presence_state = snap.state

        if prev is None:
            return  # first observation — nothing to compare against

        # Only on transitions back to being reachable.
        became_available = (
            prev in (PresenceState.SLEEPING, PresenceState.BUSY)
            and snap.state is PresenceState.AWAKE
        )
        if not became_available:
            return

        # The character just woke up or finished being busy — regenerate
        # "what they're doing" in the background (needs an LLM call).
        self._situation = None
        if not is_skip:
            threading.Thread(
                target=self._maybe_refresh_situation, args=(snap,), daemon=True
            ).start()
        else:
            self._maybe_refresh_situation(snap)

        if snap.is_forced_awake:
            return  # user initiated the wake; let them drive the reply

        if self._pending is not None:
            return  # the user already has a message waiting — that's what they'll answer

        if self._proactive_thread is not None and self._proactive_thread.is_alive():
            return  # already generating one

        now = snap.now
        if self._last_proactive_at is not None:
            gap = (now - self._last_proactive_at).total_seconds()
            if gap < PROACTIVE_COOLDOWN_MIN * 60:
                return

        # If the last turn (either direction) was recent enough, the conversation
        # is still warm — don't "reopen" it out of nowhere.
        if self._conversation.history:
            last = self._conversation.history[-1]
            age = (now - last.timestamp).total_seconds()
            if age < RECENT_CHAT_CUTOFF_MIN * 60:
                return

        if random.random() > PROACTIVE_FIRE_PROB:
            return

        reason_hint = (
            "you just woke up." if prev is PresenceState.SLEEPING
            else f"you just finished {getattr(prev, 'value', 'being busy')} — free now."
        )
        self._spawn_proactive(snap, reason_hint, is_skip=is_skip)

    def _spawn_proactive(self, snap: PresenceSnapshot, reason_hint: str, is_skip: bool = False) -> None:
        self._last_proactive_at = snap.now

        def runner():
            try:
                # Make sure situation is fresh for the new state before texting.
                self._maybe_refresh_situation(snap)
                msg = self._proactive_agent.run(
                    self._persona, snap, self._situation, reason_hint
                )
            except Exception:
                return
            if not msg:
                return
            with self._mutation_lock:
                self._conversation.add_turn(Turn(role="assistant", content=msg, timestamp=snap.now))
                self._last_assistant_reply_at = snap.now
                self._persist()

        if is_skip:
            runner()
        else:
            self._proactive_thread = threading.Thread(target=runner, daemon=True)
            self._proactive_thread.start()

    # ---------- situation (what they're doing right now) ----------
    def _situation_key_for(self, snap: PresenceSnapshot) -> tuple:
        return (snap.state.value, snap.busy_label or "", bool(snap.is_forced_awake))

    def _maybe_refresh_situation(self, snap: PresenceSnapshot) -> None:
        """Regenerate the character's 'where are they / what are they doing' only
        when the context genuinely changed — not every turn."""
        key = self._situation_key_for(snap)
        now = snap.now
        stale = (
            self._situation_at is None
            or (now - self._situation_at).total_seconds() > SITUATION_TTL_MIN * 60
        )
        if self._situation and key == self._situation_key and not stale:
            return
        try:
            line = self._context_agent.run(self._persona.self_mem, snap)
        except Exception:
            return
        if line:
            self._situation = line
            self._situation_key = key
            self._situation_at = now

    def schedule_today(self) -> list[dict]:
        return self._presence.schedule_for(self._now().date())

    def force_wake(self) -> PresenceSnapshot:
        now = self._now()
        self._forced_wake_until = now + timedelta(minutes=FORCED_WAKE_MIN)
        # If a reply was queued specifically because they were asleep, pull it
        # forward to now — being dragged awake means they'll address it in seconds.
        if self._pending is not None and self._pending.reason == "sleeping":
            self._pending.scheduled_at = now
            self._pending.reason = "forced_awake"
            self._pending.force_requested = True
        self._activity.start(
            "PresenceEngine",
            summary=f"User forcibly woke {self._persona.self_mem.name}",
        )
        return self.presence_snapshot()

    def force_answer(self) -> bool:
        """Bypass scheduled reply-delay. Caller should then call drain()."""
        if self._pending is None:
            return False
        self._pending.force_requested = True
        self._activity.start(
            "ReplyScheduler",
            summary="User forced an immediate reply",
            input_summary=f"was scheduled for {self._pending.scheduled_at.isoformat()}",
        )
        return True

    # ---------- scheduling ----------
    def _compute_reply_schedule(self, snap: PresenceSnapshot) -> tuple[str, datetime]:
        now = self._now()

        # Sleeping: reply comes after wake time (with a small groggy delay).
        if snap.state is PresenceState.SLEEPING:
            wake = snap.next_change or (now + timedelta(hours=6))
            return "sleeping", wake + timedelta(minutes=random.randint(2, 20))

        # Busy: reply comes after the busy block ends.
        if snap.state is PresenceState.BUSY:
            free = snap.next_change or (now + timedelta(minutes=30))
            return "busy", free + timedelta(minutes=random.randint(1, 10))

        # Forced-awake at night: short groggy delay.
        if snap.is_forced_awake:
            return "forced_awake", now + timedelta(seconds=random.randint(2, 10))

        # Awake. Is the conversation still warm?
        last = self._last_assistant_reply_at
        engaged = last is not None and (now - last).total_seconds() < ENGAGED_WINDOW_SEC

        if engaged:
            # ~7% chance of a fictional "real-life interruption" in the middle of a chat.
            if random.random() < 0.07:
                return "engaged_pause", now + timedelta(seconds=random.randint(60, 180))
            return "engaged", now + timedelta(seconds=random.randint(2, 18))

        # Cold chat — much more variable. Three buckets.
        roll = random.random()
        if roll < 0.55:   # snappy
            delta = timedelta(seconds=random.randint(3, 20))
        elif roll < 0.85: # "reading something else first"
            delta = timedelta(seconds=random.randint(30, 120))
        else:             # "phone was somewhere"
            delta = timedelta(seconds=random.randint(120, 300))
        return "delayed", now + delta

    # ---------- main entry points ----------
    def stream_turn(self, user_message: str) -> Iterator[dict]:
        """User sent a message. Queue + maybe start a reply."""
        now = self._now()
        snap = self._presence.snapshot(now, self._forced_wake_until)

        # Extend forced-wake as the user keeps engaging.
        if snap.is_forced_awake:
            self._forced_wake_until = now + timedelta(minutes=FORCED_WAKE_MIN)

        # Record the user turn in history no matter what — they see it immediately.
        self._conv_agent.add_user(user_message, timestamp=now)
        self._persist()

        # Merge with any existing pending schedule, or create one.
        if self._pending is not None:
            self._pending.queued_count += 1
            # Receiving more messages while waiting shouldn't push the ETA back for
            # sleeping/busy — that's tied to real world availability. For awake/delayed,
            # keep the earlier ETA too: they're planning one reply to the backlog.
        else:
            reason, scheduled_at = self._compute_reply_schedule(snap)
            self._pending = PendingReply(scheduled_at=scheduled_at, reason=reason, queued_count=1)

        # If the reply is already due, fire it inline.
        if self._pending.is_ready(now):
            yield from self._drain_inner(snap)
            return

        # Otherwise just acknowledge with a queued event.
        yield {
            "kind": "queued",
            "reason": self._pending.reason,
            "scheduled_at": self._pending.scheduled_at.isoformat(),
            "queued_count": self._pending.queued_count,
            "presence": snap.to_dict(),
        }

    def drain_stream(self) -> Iterator[dict]:
        """UI calls this when it thinks it's time (ETA passed or force pressed)."""
        if self._pending is None:
            yield {"kind": "idle"}
            return

        now = self._now()
        if not self._pending.is_ready(now):
            yield {
                "kind": "not_ready",
                "scheduled_at": self._pending.scheduled_at.isoformat(),
                "reason": self._pending.reason,
            }
            return

        snap = self._presence.snapshot(now, self._forced_wake_until)

        # If the world became "not available" again between queue and drain (e.g. they
        # went back to sleep before we got to them), reschedule.
        if snap.state is PresenceState.SLEEPING and not snap.is_forced_awake:
            wake = snap.next_change + timedelta(minutes=random.randint(2, 20))
            self._pending.scheduled_at = wake
            self._pending.reason = "sleeping"
            self._pending.force_requested = False
            yield {"kind": "re_queued", "reason": "sleeping", "scheduled_at": wake.isoformat()}
            return
        if snap.state is PresenceState.BUSY:
            free = snap.next_change + timedelta(minutes=random.randint(1, 10))
            self._pending.scheduled_at = free
            self._pending.reason = "busy"
            self._pending.force_requested = False
            yield {"kind": "re_queued", "reason": "busy", "scheduled_at": free.isoformat()}
            return

        yield from self._drain_inner(snap)

    # ---------- reply generation ----------
    def _drain_inner(self, snap: PresenceSnapshot) -> Iterator[dict]:
        self._pending = None

        # Refresh the situation if this is a new state or the cache went stale —
        # most turns this is a no-op. One extra LLM call only when needed.
        self._maybe_refresh_situation(snap)

        # Short visible "typing" delay before the first token — snappier than the
        # scheduled wait because we already paced the outer timing.
        pre_delay = 0.4 + random.random() * 1.2
        yield {
            "kind": "thinking",
            "delay_ms": int(pre_delay * 1000),
            "presence": snap.to_dict(),
        }
        time.sleep(pre_delay)

        # The reply budget scales with the weight of what the user just said —
        # a casual "hey" can never turn into a monologue.
        user_blob = _recent_user_blob(self._conversation.history)
        max_tokens = _max_tokens_for(user_blob)

        buffer: list[str] = []
        for chunk in self._conv_agent.stream_reply(
            presence=snap, situation=self._situation, max_tokens=max_tokens, timestamp=snap.now
        ):
            buffer.append(chunk)
            yield {"kind": "chunk", "text": chunk}
        reply = "".join(buffer).strip()
        self._last_assistant_reply_at = self._now()

        yield {"kind": "extracting"}
        try:
            self._memory_agent.run(user_blob, reply, self._ctx, self._persona)
        except Exception:
            pass

        self._persist()

        yield {
            "kind": "done",
            "presence": self._presence.snapshot(self._now(), self._forced_wake_until).to_dict(),
            "memory_summary": {
                "user_name": self._persona.user_mem.name,
                "traits": len(self._persona.user_mem.traits),
                "inside_jokes": len(self._persona.user_mem.inside_jokes),
                "shared_events": len(self._persona.user_mem.shared_events),
                "last_topics": self._persona.user_mem.last_topics[-3:],
            },
        }

    # ---------- persistence ----------
    def _persist(self) -> None:
        if self._storage is None:
            return
        self._storage.save_persona(self._persona)
        self._storage.save_conversation(self._conversation)


def _recent_user_blob(history: list) -> str:
    """All consecutive trailing user turns, joined — matches what the model just saw."""
    buf: list[str] = []
    for t in reversed(history):
        if t.role == "user":
            buf.append(t.content)
        else:
            break
    return "\n\n".join(reversed(buf))


def _max_tokens_for(user_blob: str) -> int:
    """Cap the reply length to match the weight of what the user said.

    A three-word 'hey' simply cannot generate a three-paragraph monologue if the
    model never gets the tokens to. Acts as a hard safety net under the prompt,
    but generous enough to let a short answer still breathe.
    """
    n = len(user_blob.strip())
    if n <= 20:   return 100   # "hey" — brief but room for 2-3 warm words
    if n <= 60:   return 220   # short casual question — 1-2 sentences
    if n <= 180:  return 420   # a paragraph of substance
    return 700                 # a lot to respond to
