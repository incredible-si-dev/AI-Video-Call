"""Last check on every sentence before it is spoken.

The prompt asks the model to follow the rules; this makes sure a slip does not
reach the call. Each sentence is cleaned for speech, stripped of secrets, and
replaced if it makes a commitment or quotes someone's private message.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import BlockedTopic, Config
from ..knowledge.secrets import REDACTED, redact
from .disclosure import owner_name

MIN_QUOTE_WORDS = 8  # this many consecutive words from a private message counts as quoting


@dataclass(frozen=True)
class Checked:
    text: str | None  # None: say nothing
    reason: str | None = None  # "commitment" | "private_quote" | "secret" | None


# The patterns need the subject right next to the verb, so "I can't promise" and
# "we will not deliver" do not match.
_COMMIT_VERBS = r"(?:deliver|ship|finish|complete|pay|sign|approve|accept|attend|join|be there|have (?:it|that|this) (?:done|ready|finished|fixed))"
_OWNER_VERBS = rf"(?:{_COMMIT_VERBS}|do (?:it|that|this))"
_COMMITMENTS = [
    r"\b(?:i|we) (?:promise|guarantee|commit|swear)\b",
    rf"\b(?:i|we)(?:'ll| will| shall) (?:definitely |certainly |absolutely )?{_COMMIT_VERBS}\b",
    r"\b(?:i|we) (?:agree|commit) to\b",
    r"\b(?:i|we) (?:accept|approve) (?:the|your|that|this|it)\b",
    r"\byou(?: have|'ve got) my word\b",
    r"\b(?:it's|that's|we have|we've got|you've got) a deal\b",
    r"\bconsider it done\b",
    r"\b(?:will|it'll|it will) (?:definitely |certainly )?be (?:done|ready|finished|delivered|fixed|shipped) (?:by|on|before|in|within|tomorrow|today|tonight)\b",
]
_COMMIT_RE = [re.compile(p, re.I) for p in _COMMITMENTS]

_MD_LEAD = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+|#{1,6}\s+|>\s+)")
_MD_INLINE = re.compile(r"[*_`#~]+")
_URL = re.compile(r"https?://\S+")


def clean_for_speech(text: str) -> str:
    """Drop markdown and web addresses; a voice cannot render them."""
    text = _MD_LEAD.sub("", text)
    text = _URL.sub("a link", text)
    text = _MD_INLINE.sub("", text)
    return " ".join(text.split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def quotes_private(sentence: str, private_texts: list[str], min_words: int = MIN_QUOTE_WORDS) -> bool:
    words = _words(sentence)
    if len(words) < min_words or not private_texts:
        return False
    grams = {" ".join(words[i:i + min_words]) for i in range(len(words) - min_words + 1)}
    for text in private_texts:
        normalised = " ".join(_words(text))
        if any(g in normalised for g in grams):
            return True
    return False


class SpeechGuard:
    def __init__(self, cfg: Config):
        self._owner = owner_name(cfg)
        self._owner_first = self._owner.split()[0].lower()
        self._private: list[str] = []
        self._used: set[str] = set()

    def begin_reply(self) -> None:
        self._private = []
        self._used = set()

    def add_private(self, texts: list[str]) -> None:
        self._private.extend(texts)

    def makes_commitment(self, sentence: str) -> bool:
        if any(p.search(sentence) for p in _COMMIT_RE):
            return True
        # "He'll deliver it by Friday" binds the owner just the same.
        who = rf"(?:he|she|they|{re.escape(self._owner_first)})"
        return bool(re.search(
            rf"\b{who}(?:'ll| will) (?:definitely |certainly |absolutely )?{_OWNER_VERBS}\b", sentence, re.I
        ))

    def check(self, sentence: str) -> Checked:
        text = clean_for_speech(sentence)
        if not text:
            return Checked(None)
        text, n_secrets = redact(text)
        if n_secrets:
            text = text.replace(REDACTED, "something I can't read out")
        if self.makes_commitment(text):
            return self._replace(
                "commitment", f"I can't commit to that on {self._owner}'s behalf, but I'll pass it on."
            )
        if quotes_private(text, self._private):
            return self._replace(
                "private_quote", "I'd rather not quote that message word for word, but that's the gist of it."
            )
        return Checked(text, "secret" if n_secrets else None)

    def _replace(self, reason: str, line: str) -> Checked:
        # Say the replacement once per reply; drop further offending sentences.
        if reason in self._used:
            return Checked(None, reason)
        self._used.add(reason)
        return Checked(line, reason)


def match_blocked(text: str, topics: list[BlockedTopic]) -> BlockedTopic | None:
    """Keyword check on what the participant said. The prompt covers phrasing
    the keywords miss; this guarantees the listed ones never reach the LLM."""
    low = " ".join(re.findall(r"[a-z0-9']+", text.lower()))
    for topic in topics:
        for kw in topic.keywords:
            k = " ".join(re.findall(r"[a-z0-9']+", kw.lower()))
            if k and re.search(rf"\b{re.escape(k)}\b", low):
                return topic
    return None


def decline_line(cfg: Config) -> str:
    return f"That's not something I can get into here. I'll make a note so {owner_name(cfg)} can follow up with you."
