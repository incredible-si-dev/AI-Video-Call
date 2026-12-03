"""What the LLM is shown of the call so far.

Recent turns are kept word for word; once they outgrow the budget the oldest
half is folded into a running summary, so a 60-minute call never overflows the
context window and the prompt stays short enough to answer quickly.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from ..engines.base import LLMEngine, complete

log = logging.getLogger(__name__)

_COMPACT_PROMPT = (
    "You keep running notes of a call for an AI stand-in. Merge the existing notes and the new "
    "transcript excerpt into updated notes of at most 150 words. Keep names, facts, decisions, "
    "open questions and anything that was promised a follow-up. Plain sentences, no lists."
)


class Conversation:
    def __init__(self, system_prompt: Callable[[str], str], recent_chars: int):
        self._system_prompt = system_prompt  # called with the running summary
        self.recent_chars = recent_chars
        self.turns: list[dict[str, str]] = []
        self.summary = ""
        self._compacting = False

    def add_user(self, text: str) -> None:
        self._add("user", text)

    def add_assistant(self, text: str) -> None:
        self._add("assistant", text)

    def _add(self, role: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        # Adjacent messages from the same side are merged: chat templates expect
        # alternating roles, and a participant who pauses mid-thought is one turn.
        if self.turns and self.turns[-1]["role"] == role:
            self.turns[-1]["content"] += " " + text
        else:
            self.turns.append({"role": role, "content": text})

    def messages(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self._system_prompt(self.summary)}, *({**t} for t in self.turns)]

    def needs_compaction(self) -> bool:
        return (
            not self._compacting
            and len(self.turns) > 4
            and sum(len(t["content"]) for t in self.turns) > self.recent_chars
        )

    async def compact(self, llm: LLMEngine) -> None:
        """Summarise the older half of the turns. Safe to run in the background:
        turns added meanwhile are untouched."""
        if self._compacting:
            return
        self._compacting = True
        try:
            cut = len(self.turns) // 2
            if self.turns[cut]["role"] == "assistant":
                cut += 1  # keep a user message first in what remains
            old = self.turns[:cut]
            excerpt = "\n".join(
                f"{'Participant' if t['role'] == 'user' else 'Stand-in'}: {t['content']}" for t in old
            )
            notes = await complete(
                llm,
                [
                    {"role": "system", "content": _COMPACT_PROMPT},
                    {"role": "user", "content": f"Existing notes:\n{self.summary or '(none)'}\n\nNew excerpt:\n{excerpt}"},
                ],
                max_tokens=300,
            )
            if notes:
                self.summary = notes
                del self.turns[:cut]
        except Exception:
            log.exception("conversation compaction failed; keeping full history")
        finally:
            self._compacting = False
