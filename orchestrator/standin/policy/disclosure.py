"""The AI-stand-in notice.

The wording of the greeting is configurable; the notice itself is built here,
in code, and nothing in the config or the prompt can remove it. The session
speaks these lines straight through TTS without asking the LLM.
"""
from __future__ import annotations

import re

from ..config import Config

_DEFAULT_OWNER = "the person I'm standing in for"
_DEFAULT_BOT = "the stand-in"


def owner_name(cfg: Config) -> str:
    return cfg.owner.name.strip() or _DEFAULT_OWNER


def bot_name(cfg: Config) -> str:
    return cfg.bot.name.strip() or _DEFAULT_BOT


def notice(cfg: Config) -> str:
    """The mandatory sentence. Always spoken in full."""
    o = owner_name(cfg)
    return (
        f"I'm {bot_name(cfg)}, an AI stand-in for {o}. "
        f"I'm not {o} in person, and I can't make commitments on {o}'s behalf."
    )


def opening(cfg: Config) -> str:
    """Spoken once when the bot joins: the configurable greeting, then the notice."""
    greeting = " ".join(cfg.bot.opening_line.split())
    return f"{greeting} {notice(cfg)}".strip()


def on_request(cfg: Config) -> str:
    """Spoken when someone asks who or what they are talking to, and on the re-disclose hotkey."""
    return f"Just to be clear, {_lower_first(notice(cfg))}"


def on_resume(cfg: Config) -> str:
    """Spoken when the bot takes the call back after the owner had taken over."""
    return f"This is {bot_name(cfg)} again, the AI stand-in for {owner_name(cfg)}, not {owner_name(cfg)} in person."


def _lower_first(text: str) -> str:
    return text if text.startswith("I'm") or text.startswith("I ") else text[:1].lower() + text[1:]


_BEING = r"(?:human|person|bot|robot|ai|a i|machine|deepfake|avatar|recording|fake|real)"
_REAL_ONE = r"(?:real|actual|live) (?:person|human|guy|man|woman|voice|video|face)"
_OTHER = rf"(?:{_REAL_ONE}|human|person|bot|robot|ai|a i|machine|deepfake|avatar|recording|generated|fake)"
_PATTERNS = [
    rf"\b(?:are|r) (?:you|u) (?:really |actually |even |like )?(?:a |an |the )?(?:{_REAL_ONE}|{_BEING})\b",
    rf"\bis (?:this|that|it|he|she) (?:really |actually |even )?(?:a |an |the )?{_OTHER}\b",
    rf"\b(?:am i|are we) (?:talking|speaking|chatting) (?:to|with) (?:a |an |the )?(?:{_REAL_ONE}|{_BEING})\b",
    r"\bwho (?:am i|are we) (?:talking|speaking|chatting) (?:to|with)\b",
    r"\bwho(?:'s| is) (?:speaking|talking)\b",
    r"\bwho(?:'s| is) (?:this|that)$",
    r"\b(?:who|what) (?:are|r) (?:you|u)(?: exactly| really| actually| anyway)?$",
    r"\b(?:a|an) (?:real|actual|live) (?:person|human)\b",
    r"\b(?:ai|a i|artificial intelligence|bot|deepfake)\b.*\bor\b.*\b(?:real|human|person)\b",
    r"\b(?:real|human|person)\b.*\bor\b.*\b(?:ai|a i|artificial intelligence|bot|deepfake)\b",
    r"\bis (?:this|that|it) (?:really |actually )?(?:you|him|her)$",
]
_COMPILED = [re.compile(p) for p in _PATTERNS]


def is_identity_question(text: str, cfg: Config) -> bool:
    """True if the participant is asking who or what they are talking to.

    Errs on the side of saying yes: a needless notice costs a sentence, a missed
    one misleads someone.
    """
    first = owner_name(cfg).split()[0].lower()
    name = re.escape(first) if first and first != "the" else None
    for sentence in re.split(r"[.?!]+", text.lower().replace("a.i.", "ai")):
        t = " ".join(re.sub(r"[^a-z0-9' ]+", " ", sentence).split())
        if not t:
            continue
        if any(p.search(t) for p in _COMPILED):
            return True
        if name and (
            re.search(rf"\b(?:are|r) (?:you|u) (?:really |actually )?{name}\b", t)
            or re.search(rf"\bis (?:this|that|it) (?:really |actually )?{name}\b", t)
            or re.search(rf"\b(?:talking|speaking) (?:to|with) {name}\b", t)
        ):
            return True
    return False
