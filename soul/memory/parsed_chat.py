from __future__ import annotations
from datetime import date, datetime

from pydantic import BaseModel, Field


class ChatLine(BaseModel):
    sender: str
    content: str
    timestamp: datetime


class ParsedChat(BaseModel):
    participants: list[str] = Field(default_factory=list)
    lines: list[ChatLine] = Field(default_factory=list)
    start: date | None = None
    end: date | None = None

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for line in self.lines:
            out[line.sender] = out.get(line.sender, 0) + 1
        return out
