"""Tokenisation shared by the embedder and the index."""
from __future__ import annotations

import re

STOPWORDS: frozenset[str] = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being am
    do does did done have has had it its this that these those there here i me my we our you your he him
    his she her they them their what which who whom whose when where why how can could would should will
    shall may might must not no yes so than then too very just about into over under again also any some
    all each more most other such only own same up down out off""".split()
)

_CAMEL1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_WORD = re.compile(r"[^\W_]+")


def tokens(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens (length >= 2); camelCase and snake_case are split."""
    s = _CAMEL2.sub(r"\1 \2", _CAMEL1.sub(r"\1 \2", text))
    return [w.lower() for w in _WORD.findall(s) if len(w) >= 2]


def significant_terms(text: str, limit: int = 32) -> list[str]:
    """Distinct non-stopword tokens in order of appearance."""
    out: list[str] = []
    seen: set[str] = set()
    for t in tokens(text):
        if t in STOPWORDS or t in seen:
            continue
        seen.add(t)
        out.append(t)
        if len(out) >= limit:
            break
    return out
