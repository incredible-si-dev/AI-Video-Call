"""Split text into speakable pieces so the first audio comes back quickly.

Sentences are split first. A sentence longer than the limit is cut at the last
comma/semicolon/colon/dash that fits, else at the last space. The first piece
gets a smaller limit than the rest because it decides time-to-first-audio.
"""
from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n+")
_CLAUSE_BREAKS = ",;:—–"
_MIN_PIECE = 20  # do not cut so early that the piece is a stub


def split_text(text: str, first_max: int = 120, max_chars: int = 240) -> list[str]:
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text.strip()):
        rest = " ".join(sentence.split())
        while rest:
            limit = first_max if not pieces else max_chars
            if len(rest) <= limit:
                pieces.append(rest)
                break
            cut = _cut_point(rest, limit)
            pieces.append(rest[:cut].strip())
            rest = rest[cut:].strip()
    return [p for p in pieces if p]


def _cut_point(s: str, limit: int) -> int:
    window = s[: limit + 1]
    best = max((window.rfind(c) for c in _CLAUSE_BREAKS), default=-1)
    if best >= _MIN_PIECE:
        return best + 1
    space = window.rfind(" ")
    if space >= _MIN_PIECE:
        return space
    return limit
