from __future__ import annotations
import json
import re


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict:
    """Lenient JSON extraction — strips markdown fences, picks the first {...}."""
    cleaned = _FENCE.sub("", text.strip()).strip()
    match = _JSON_BLOCK.search(cleaned)
    if match is None:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
