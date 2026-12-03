"""Cut a token stream into sentences so TTS can start on the first one."""
from __future__ import annotations

import re

_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "approx", "no",
                  "e.g", "i.e", "inc", "ltd", "fig"}
# A terminator, optional closing quotes/brackets, then whitespace.
_BOUNDARY = re.compile(r"[.!?…]+[\"')\]]*\s+")
_SOFT = re.compile(r"[,;:—]\s+")


class SentenceChunker:
    def __init__(self, max_chars: int = 200):
        self.max_chars = max_chars
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        pos = 0
        while True:
            m = _BOUNDARY.search(self._buf, pos)
            if not m:
                break
            candidate = self._buf[:m.end()].strip()
            if _is_abbreviation(candidate):
                pos = m.end()
                continue
            out.append(candidate)
            self._buf = self._buf[m.end():]
            pos = 0
        # A long run with no full stop: break at the last comma rather than keep the caller waiting.
        while len(self._buf) > self.max_chars:
            cut = None
            for m in _SOFT.finditer(self._buf, 0, self.max_chars):
                cut = m.end()
            if cut is None:
                cut = self._buf.rfind(" ", 0, self.max_chars) + 1 or self.max_chars
            out.append(self._buf[:cut].strip())
            self._buf = self._buf[cut:]
        return [s for s in out if s]

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []


def _is_abbreviation(sentence: str) -> bool:
    if not sentence.endswith("."):
        return False
    last = sentence.rstrip(".").split()[-1].lower() if sentence.rstrip(".").split() else ""
    last = last.lstrip("(\"'")
    return last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha() and last not in ("i", "a"))
