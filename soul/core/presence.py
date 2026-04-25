"""Deterministic per-character daily presence: sleep / busy / awake.

All schedules are seeded from the persona UUID + date, so the same character has a
stable but varied daily rhythm — different bedtimes, different busy blocks — without
needing persistence or randomness at request time. Works offline; reads local clock.
"""
from __future__ import annotations
import hashlib
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from enum import Enum
from uuid import UUID


BUSY_LABELS = [
    "in a meeting",
    "cooking something",
    "at the gym",
    "running errands",
    "on a long call with family",
    "reading a book they can't put down",
    "out for a walk",
    "deep in work",
    "picking up groceries",
    "catching up with an old friend",
    "at the dentist",
    "cleaning the apartment",
    "fixing something around the house",
    "in the shower",
]


class PresenceState(str, Enum):
    AWAKE = "awake"
    SLEEPING = "sleeping"
    BUSY = "busy"


@dataclass
class PresenceSnapshot:
    state: PresenceState
    now: datetime
    next_change: datetime | None = None
    busy_label: str = ""
    is_just_woken: bool = False
    is_forced_awake: bool = False
    minutes_since_wake: int = 0
    hours_slept: float = 0.0
    today_sleep_start: datetime | None = None
    today_wake_time: datetime | None = None
    is_late_night: bool = False
    is_weekend: bool = False

    # ---------- human-language fragments ----------
    def to_prompt_fragment(self) -> str:
        lines: list[str] = []
        dayname = self.now.strftime("%A")
        time_str = self.now.strftime("%I:%M %p").lstrip("0").lower()
        lines.append(f"It is {dayname}, {self.now.strftime('%B %d, %Y')}, {time_str} local time.")

        if self.state is PresenceState.SLEEPING:
            lines.append(f"You were asleep — you've been in bed about {self.hours_slept:.1f} hours.")

        elif self.is_forced_awake:
            lines.append(
                f"You were asleep and the user just dragged you awake at {time_str} "
                f"after only {self.hours_slept:.1f} hours of sleep."
            )
            lines.append(
                "React authentically to being woken: groggy, annoyed, worried something's wrong, "
                "or whatever fits YOUR character. It should cost them a little. Don't pretend to be fresh."
            )

        elif self.state is PresenceState.BUSY:
            lines.append(f"You are currently {self.busy_label}.")
            lines.append("Keep it short — you're genuinely occupied. You can promise to talk later.")

        elif self.is_just_woken:
            lines.append(f"You just woke up {self.minutes_since_wake} min ago — still groggy, hair everywhere.")

        if self.is_late_night and self.state is PresenceState.AWAKE and not self.is_forced_awake:
            lines.append("It's late night. You're up for your own reasons. Your thoughts come rawer.")

        if self.is_weekend and self.state is PresenceState.AWAKE:
            lines.append("It's the weekend. Your rhythm is slower.")

        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "now": self.now.isoformat(),
            "next_change": self.next_change.isoformat() if self.next_change else None,
            "busy_label": self.busy_label,
            "is_just_woken": self.is_just_woken,
            "is_forced_awake": self.is_forced_awake,
            "minutes_since_wake": self.minutes_since_wake,
            "hours_slept": round(self.hours_slept, 2),
            "today_sleep_start": self.today_sleep_start.isoformat() if self.today_sleep_start else None,
            "today_wake_time": self.today_wake_time.isoformat() if self.today_wake_time else None,
            "is_late_night": self.is_late_night,
            "is_weekend": self.is_weekend,
        }


class PresenceEngine:
    def __init__(self, persona_id: UUID | str):
        self._persona_id = str(persona_id)

    def _seed(self, day: date, salt: str) -> int:
        s = f"{self._persona_id}|{day.isoformat()}|{salt}"
        return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)

    def _sleep_window(self, day: date) -> tuple[datetime, datetime]:
        """The sleep episode that *starts* on evening of `day`. May cross midnight."""
        rng = random.Random(self._seed(day, "sleep"))
        night_owl = rng.random() < 0.12  # ~12% of days the character stays up very late

        if night_owl:
            hour = rng.choice([1, 2, 3])
            minute = rng.randrange(0, 60)
            start = datetime.combine(day + timedelta(days=1), time(hour, minute))
        else:
            hour_choice = rng.choice([22, 23, 23, 23, 0, 0])  # weighted toward 23
            minute = rng.randrange(0, 60)
            if hour_choice == 0:
                start = datetime.combine(day + timedelta(days=1), time(0, minute))
            else:
                start = datetime.combine(day, time(hour_choice, minute))
        duration_h = max(4.5, min(10.0, rng.gauss(7.5, 1.2)))
        return start, start + timedelta(hours=duration_h)

    def _busy_blocks(
        self, day: date, wake: datetime, bed: datetime
    ) -> list[tuple[datetime, datetime, str]]:
        rng = random.Random(self._seed(day, "busy"))
        awake_min = int((bed - wake).total_seconds() / 60)
        if awake_min < 180:
            return []
        n = rng.choices([0, 1, 2, 3], weights=[20, 45, 25, 10])[0]
        blocks: list[tuple[datetime, datetime, str]] = []
        for _ in range(n):
            start_offset = rng.randrange(45, max(60, awake_min - 90))
            duration = rng.randrange(30, 90)
            start = wake + timedelta(minutes=start_offset)
            end = start + timedelta(minutes=duration)
            if end >= bed:
                continue
            label = rng.choice(BUSY_LABELS)
            blocks.append((start, end, label))
        blocks.sort()
        return blocks

    def snapshot(
        self,
        now: datetime,
        forced_wake_until: datetime | None = None,
    ) -> PresenceSnapshot:
        today = now.date()
        yesterday = today - timedelta(days=1)

        prev_start, prev_end = self._sleep_window(yesterday)
        cur_start, cur_end = self._sleep_window(today)

        in_prev_sleep = prev_start <= now < prev_end
        in_cur_sleep = cur_start <= now < cur_end
        is_sleeping = in_prev_sleep or in_cur_sleep

        # Forced wake overrides sleep
        if is_sleeping and forced_wake_until and now < forced_wake_until:
            slept = now - (prev_start if in_prev_sleep else cur_start)
            return PresenceSnapshot(
                state=PresenceState.AWAKE,
                now=now,
                next_change=forced_wake_until,
                is_forced_awake=True,
                hours_slept=max(0, slept.total_seconds() / 3600),
                today_sleep_start=cur_start,
                today_wake_time=prev_end if in_prev_sleep else cur_end,
                is_late_night=_is_late_night(now),
                is_weekend=_is_weekend(now),
            )

        if is_sleeping:
            if in_prev_sleep:
                slept = now - prev_start
                next_change = prev_end
            else:
                slept = now - cur_start
                next_change = cur_end
            return PresenceSnapshot(
                state=PresenceState.SLEEPING,
                now=now,
                next_change=next_change,
                hours_slept=max(0, slept.total_seconds() / 3600),
                today_sleep_start=cur_start,
                today_wake_time=next_change,
                is_late_night=_is_late_night(now),
                is_weekend=_is_weekend(now),
            )

        # Awake — determine the current waking window (wake → bed).
        current_wake = prev_end
        current_bed = cur_start
        if now < current_wake:  # safety
            current_wake = now
        if current_bed <= now:  # safety
            current_bed = now + timedelta(hours=1)

        minutes_since_wake = max(0, int((now - current_wake).total_seconds() / 60))
        is_just_woken = minutes_since_wake < 20

        for start, end, label in self._busy_blocks(today, current_wake, current_bed):
            if start <= now < end:
                return PresenceSnapshot(
                    state=PresenceState.BUSY,
                    now=now,
                    next_change=end,
                    busy_label=label,
                    today_sleep_start=current_bed,
                    today_wake_time=current_wake,
                    minutes_since_wake=minutes_since_wake,
                    is_late_night=_is_late_night(now),
                    is_weekend=_is_weekend(now),
                )

        # Plain awake. Next change = next busy block OR bedtime, whichever comes first.
        upcoming = [s for s, _, _ in self._busy_blocks(today, current_wake, current_bed) if s > now]
        next_change = min(upcoming + [current_bed])
        return PresenceSnapshot(
            state=PresenceState.AWAKE,
            now=now,
            next_change=next_change,
            is_just_woken=is_just_woken,
            minutes_since_wake=minutes_since_wake,
            today_sleep_start=current_bed,
            today_wake_time=current_wake,
            is_late_night=_is_late_night(now),
            is_weekend=_is_weekend(now),
        )

    # --- Schedule preview for the UI ---
    def schedule_for(self, day: date) -> list[dict]:
        yesterday = day - timedelta(days=1)
        _, wake = self._sleep_window(yesterday)
        bed, _ = self._sleep_window(day)
        items: list[dict] = [
            {"kind": "wake", "at": wake.isoformat()},
        ]
        for start, end, label in self._busy_blocks(day, wake, bed):
            items.append({"kind": "busy", "at": start.isoformat(), "until": end.isoformat(), "label": label})
        items.append({"kind": "bed", "at": bed.isoformat()})
        items.sort(key=lambda it: it["at"])
        return items


def _is_late_night(now: datetime) -> bool:
    return now.hour >= 23 or now.hour < 5


def _is_weekend(now: datetime) -> bool:
    return now.weekday() >= 5
