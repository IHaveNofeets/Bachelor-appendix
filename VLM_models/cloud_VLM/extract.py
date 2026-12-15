"""Pull a JSON object out of a chat answer."""
import json
import re
from typing import Optional

FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S | re.I)


def _balanced(text: str, start: int) -> Optional[str]:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json(text: str):
    if not text:
        return None
    for block in reversed(FENCE.findall(text)):
        try:
            return json.loads(block)
        except ValueError:
            pass
    i = text.find("{")
    while i != -1:
        cand = _balanced(text, i)
        if cand:
            try:
                return json.loads(cand)
            except ValueError:
                pass
        i = text.find("{", i + 1)
    return None
