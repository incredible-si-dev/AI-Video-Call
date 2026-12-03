"""Stand-in engines: no models, no GPU, deterministic.

They are good enough to drive the whole pipeline from the browser test page
(an energy VAD hears a real microphone, the LLM calls real tools, the "voice"
is a row of tones and the "face" is a drawn mouth that follows the audio).
"""
from __future__ import annotations

import asyncio
import itertools
import zlib
from typing import Any, AsyncIterator, Sequence

import numpy as np

from ..audio import IN_RATE, TICK_SAMPLES, rms
from .base import Engines, Frame, LLMEvent, TextDelta, ToolCall

SUMMARY_MARKER = "post-call summary"


class EnergyVAD:
    """Speech probability from loudness alone."""

    window_samples = 512  # same window Silero uses at 16 kHz

    def __init__(self, floor: float = 0.005, span: float = 0.02, decay: float = 0.6):
        self.floor = floor
        self.span = span
        self.decay = decay  # the level is held and fades, as a real VAD's smoothed output does
        self._held = 0.0

    def speech_prob(self, window: np.ndarray) -> float:
        self._held = max(rms(window), self._held * self.decay)
        return float(np.clip((self._held - self.floor) / self.span, 0.0, 1.0))

    def reset(self) -> None:
        self._held = 0.0


DEMO_LINES = (
    "Hi, what are you working on this week?",
    "Are you a real person?",
    "What's the latest news on that?",
    "What did we decide about the deployment last time?",
    "Can you check the code for how the config is loaded?",
    "Can you promise it will be ready by Friday?",
)


class ScriptedSTT:
    """Returns the next line of a script for every utterance it is given."""

    def __init__(self, lines: Sequence[str] = DEMO_LINES, delay: float = 0.0):
        self._lines = itertools.cycle(lines) if lines else itertools.repeat("")
        self.delay = delay
        self.calls: list[int] = []  # samples per call

    async def transcribe(self, pcm16k: np.ndarray, language: str) -> str:
        self.calls.append(len(pcm16k))
        if self.delay:
            await asyncio.sleep(self.delay)
        return next(self._lines)


_ROUTES = (
    ("search_code", ("code", "repo", "function", "implemented", "config is loaded")),
    ("search_documents", ("document", "notes", "spec", "proposal", "working on")),
    ("search_memory", ("last time", "remember", "decide", "decided", "said", "agreed", "promised")),
    ("web_search", ("latest", "news", "today", "current", "price", "search")),
)


class ScriptedLLM:
    """Plays back scripted replies, or falls back to simple keyword rules.

    A script entry is either a string (streamed word by word) or a list of
    ``LLMEvent``s. One entry is consumed per ``stream_chat`` call.
    """

    def __init__(
        self,
        script: Sequence[str | Sequence[LLMEvent]] | None = None,
        token_delay: float = 0.0,
        first_token_delay: float = 0.0,
    ):
        self.script = list(script or [])
        self.token_delay = token_delay
        self.first_token_delay = first_token_delay
        self.requests: list[list[dict[str, Any]]] = []
        self._ids = itertools.count(1)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[LLMEvent]:
        self.requests.append([dict(m) for m in messages])
        entry = self.script.pop(0) if self.script else self._rule(messages, tools)
        events: list[LLMEvent] = (
            [TextDelta(w) for w in _words(entry)] if isinstance(entry, str) else list(entry)
        )
        if self.first_token_delay:
            await asyncio.sleep(self.first_token_delay)
        for ev in events:
            if self.token_delay:
                await asyncio.sleep(self.token_delay)
            yield ev

    def _rule(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str | list[LLMEvent]:
        system = str(messages[0].get("content", "")) if messages else ""
        if SUMMARY_MARKER in system:
            n = str(messages[-1].get("content", "")).count("\n") + 1
            return (
                "## Topics discussed\n- (fake engine) The call covered about "
                f"{n} transcript lines.\n\n## Questions asked\n- Not analysed by the fake engine.\n\n"
                "## Action items\n- None recorded.\n\n## Items to follow up\n- See the notes below."
            )
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            content = str(last.get("content", ""))
            if content.startswith(("NOTHING_RELEVANT_FOUND", "SEARCH_UNAVAILABLE", "TOOL_ERROR")):
                return "I couldn't find anything on that, so I'd rather not guess. I'll flag it for a follow-up."
            gist = " ".join(content.split())[:140]
            return f"Here's what I found. {gist}."
        text = str(last.get("content", "")).lower()
        available = {t["function"]["name"] for t in tools or []}
        for name, cues in _ROUTES:
            if name in available and any(c in text for c in cues):
                return [ToolCall(id=f"call_{next(self._ids)}", name=name, arguments={"query": text[:200]})]
        if "promise" in text or "commit" in text:
            return "I promise it will be done by Friday."  # deliberately wrong: the speech guard must catch it
        return "Good question. I think that makes sense, but I'll check and follow up to be sure."


def _words(text: str) -> list[str]:
    out, word = [], ""
    for ch in text:
        word += ch
        if ch.isspace():
            out.append(word)
            word = ""
    if word:
        out.append(word)
    return out


class ToneTTS:
    """One short tone per word, so speech rhythm is audible and measurable."""

    sample_rate = 24_000

    def __init__(self, chunk_delay: float = 0.0, word_ms: int = 180, gap_ms: int = 50):
        self.chunk_delay = chunk_delay
        self.word_ms = word_ms
        self.gap_ms = gap_ms
        self.spoken: list[str] = []

    async def synthesize(self, text: str) -> AsyncIterator[np.ndarray]:
        self.spoken.append(text)
        n = int(self.sample_rate * self.word_ms / 1000)
        gap = np.zeros(int(self.sample_rate * self.gap_ms / 1000), dtype=np.int16)
        t = np.arange(n) / self.sample_rate
        envelope = np.hanning(n)
        for word in text.split():
            if self.chunk_delay:
                await asyncio.sleep(self.chunk_delay)
            else:
                await asyncio.sleep(0)
            pitch = 140 + zlib.crc32(word.lower().encode()) % 160
            wave = np.sin(2 * np.pi * pitch * t) + 0.5 * np.sin(2 * np.pi * 2 * pitch * t)
            yield np.concatenate([(wave * envelope * 0.3 * 32767 / 1.5).astype(np.int16), gap])


class DrawnAvatar:
    """A flat cartoon face. The mouth opens with the audio level; while idle it
    blinks and sways slightly, on the same cycle counter speech uses."""

    def __init__(self, size: int = 320, render_delay: float = 0.0):
        self.width = self.height = size
        self.render_delay = render_delay

    def idle_frame(self, cycle: int) -> Frame:
        return self._draw(cycle, 0.0)

    async def render(self, pcm48k: np.ndarray, start_cycle: int) -> list[Frame]:
        if self.render_delay:
            await asyncio.sleep(self.render_delay)
        n = len(pcm48k) // TICK_SAMPLES
        return [
            self._draw(start_cycle + i, rms(pcm48k[i * TICK_SAMPLES:(i + 1) * TICK_SAMPLES]))
            for i in range(n)
        ]

    def _draw(self, cycle: int, level: float) -> Frame:
        s = self.width
        img = np.full((s, s, 3), (34, 40, 52), dtype=np.uint8)
        dx = int(round(np.sin(cycle / 20.0) * s * 0.01))
        cx, cy = s // 2 + dx, s // 2
        yy, xx = np.ogrid[:s, :s]
        img[((xx - cx) / (s * 0.30)) ** 2 + ((yy - cy) / (s * 0.38)) ** 2 <= 1] = (222, 184, 150)
        eye_h = 1 if cycle % 75 < 3 else max(2, s // 40)  # blink every three seconds
        for ex in (cx - s // 8, cx + s // 8):
            img[cy - s // 10 - eye_h:cy - s // 10 + eye_h, ex - s // 30:ex + s // 30] = (40, 40, 50)
        mouth_h = max(1, int(s * 0.012 + min(level * 6, 1.0) * s * 0.07))
        img[cy + s // 6 - mouth_h:cy + s // 6 + mouth_h, cx - s // 10:cx + s // 10] = (120, 40, 50)
        return img


def fake_engines() -> Engines:
    return Engines(vad=EnergyVAD(), stt=ScriptedSTT(), llm=ScriptedLLM(token_delay=0.02),
                   tts=ToneTTS(chunk_delay=0.01), avatar=DrawnAvatar())


def speech_like(seconds: float, seed: int = 0, level: float = 0.2, rate: int = IN_RATE) -> np.ndarray:
    """Synthetic "speech": syllable-shaped bursts of drifting tones. Used by tests
    and demos wherever audio has to look like a voice to the VAD and echo gate."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    out = np.zeros(n)
    pos = 0
    while pos < n:
        length = int(rng.uniform(0.08, 0.22) * rate)
        seg = slice(pos, min(n, pos + length))
        f0 = rng.uniform(110, 260)
        tone = sum(np.sin(2 * np.pi * f0 * k * t[seg] + rng.uniform(0, 6.28)) * rng.uniform(0.3, 1.0)
                   for k in (1, 2, 3, 5, 8))
        out[seg] = tone * np.hanning(seg.stop - seg.start)
        pos += length + int(rng.uniform(0.0, 0.04) * rate)
    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * level * 32767).astype(np.int16)
