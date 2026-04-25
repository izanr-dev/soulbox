from __future__ import annotations
import re
from datetime import datetime
from pathlib import Path

from ..memory.parsed_chat import ChatLine, ParsedChat


# iOS export:   "[12/04/23, 14:32:15] John Doe: hello"
_IOS = re.compile(
    r"^\[?(?P<date>\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})(?:,|\s)\s*"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\]\s*"
    r"(?P<sender>[^:]{1,80}?):\s+(?P<body>.*)$"
)
# Android export: "12/04/23, 14:32 - John Doe: hello"
_ANDROID = re.compile(
    r"^(?P<date>\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}),?\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\s+[-–]\s+"
    r"(?P<sender>[^:]{1,80}?):\s+(?P<body>.*)$"
)

_DATE_FORMATS = [
    "%d/%m/%y %H:%M:%S", "%d/%m/%y %H:%M",
    "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
    "%m/%d/%y %H:%M:%S", "%m/%d/%y %H:%M",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M",
    "%d.%m.%y %H:%M", "%d.%m.%Y %H:%M",
    "%d/%m/%y %I:%M %p", "%m/%d/%y %I:%M %p",
]

_MEDIA_MARKERS = {
    "<Media omitted>", "image omitted", "video omitted", "audio omitted",
    "sticker omitted", "GIF omitted", "document omitted",
    "<Multimedia omitido>", "imagen omitida", "vídeo omitido", "audio omitido",
}


def _parse_timestamp(date_s: str, time_s: str) -> datetime | None:
    # Normalize separators
    d = date_s.replace(".", "/").replace("-", "/")
    t = time_s.strip().upper().replace(" ", " ")
    combined = f"{d} {t}"
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(combined, fmt)
        except ValueError:
            continue
    return None


class WhatsAppParser:
    """Parse an exported WhatsApp chat .txt file into a ParsedChat."""

    @staticmethod
    def parse(path: str | Path) -> ParsedChat:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        return WhatsAppParser.parse_text(text)

    @staticmethod
    def parse_text(text: str) -> ParsedChat:
        lines: list[ChatLine] = []
        current: ChatLine | None = None

        for raw in text.splitlines():
            raw = raw.replace(" ", " ").replace("‎", "").rstrip()
            if not raw:
                continue
            m = _IOS.match(raw) or _ANDROID.match(raw)
            if m is None:
                # continuation of the previous message
                if current is not None:
                    current.content += "\n" + raw
                continue
            if current is not None:
                lines.append(current)
            ts = _parse_timestamp(m.group("date"), m.group("time")) or datetime.utcnow()
            body = m.group("body").strip()
            sender = m.group("sender").strip()
            if any(mark in body for mark in _MEDIA_MARKERS):
                body = "[media]"
            current = ChatLine(sender=sender, content=body, timestamp=ts)

        if current is not None:
            lines.append(current)

        # Heuristic: drop "senders" that only appear once with system-sounding text.
        lines = [ln for ln in lines if not _looks_like_system(ln)]

        participants = _rank_participants(lines)
        start = lines[0].timestamp.date() if lines else None
        end = lines[-1].timestamp.date() if lines else None

        return ParsedChat(participants=participants, lines=lines, start=start, end=end)


def _looks_like_system(line: ChatLine) -> bool:
    low = line.content.lower()
    markers = (
        "end-to-end encrypted", "messages and calls", "created group",
        "added you", "changed the subject", "changed this group",
        "you deleted this message", "this message was deleted",
    )
    return any(m in low for m in markers)


def _rank_participants(lines: list[ChatLine]) -> list[str]:
    counts: dict[str, int] = {}
    for ln in lines:
        counts[ln.sender] = counts.get(ln.sender, 0) + 1
    return [name for name, _ in sorted(counts.items(), key=lambda kv: -kv[1])]
