"""An in-memory timeline of agent activity — what each agent did, for how long, with what I/O.

Purpose: visibility for demos / eval. Not a log file. Bounded ring of recent events.
"""
from __future__ import annotations
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime


def _trunc(text: str, limit: int = 140) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass
class AgentEvent:
    id: str
    agent: str
    started_at: datetime
    ended_at: datetime | None = None
    duration_ms: int | None = None
    status: str = "running"   # running | ok | error
    summary: str = ""
    input_summary: str = ""
    output_summary: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "agent": self.agent,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "summary": self.summary,
            "input_summary": self.input_summary,
            "output_summary": self.output_summary,
            "metadata": self.metadata,
        }


class ActivityLog:
    def __init__(self, max_events: int = 200) -> None:
        self._events: deque[AgentEvent] = deque(maxlen=max_events)

    def start(
        self,
        agent: str,
        summary: str = "",
        input_summary: str = "",
        metadata: dict | None = None,
    ) -> AgentEvent:
        ev = AgentEvent(
            id=uuid.uuid4().hex[:8],
            agent=agent,
            started_at=datetime.now(),
            summary=summary or f"{agent} running",
            input_summary=_trunc(input_summary),
            metadata=dict(metadata or {}),
        )
        self._events.append(ev)
        return ev

    def finish(
        self,
        ev: AgentEvent,
        output_summary: str = "",
        status: str = "ok",
        metadata: dict | None = None,
    ) -> None:
        ev.ended_at = datetime.now()
        ev.duration_ms = int((ev.ended_at - ev.started_at).total_seconds() * 1000)
        ev.status = status
        if output_summary:
            ev.output_summary = _trunc(output_summary, 200)
        if metadata:
            ev.metadata.update(metadata)

    def snapshot(self) -> list[dict]:
        # Most recent first — easier to render.
        return [ev.to_dict() for ev in reversed(self._events)]
