"""Interfaces every model engine implements. Real engines are thin clients to
their own containers; the fakes in ``fake.py`` let everything else be built and
tested before a GPU server exists."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol, Union

import numpy as np

Frame = np.ndarray  # uint8, height x width x 3, RGB


class VADEngine(Protocol):
    window_samples: int  # samples per window at 16 kHz

    def speech_prob(self, window: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class STTEngine(Protocol):
    async def transcribe(self, pcm16k: np.ndarray, language: str) -> str: ...


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


LLMEvent = Union[TextDelta, ToolCall]


class LLMEngine(Protocol):
    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[LLMEvent]:
        """Messages and tools use the OpenAI chat-completions shapes."""
        ...


class TTSEngine(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> AsyncIterator[np.ndarray]:
        """Yield int16 mono PCM chunks at ``sample_rate`` as they are produced."""
        ...


class AvatarEngine(Protocol):
    width: int
    height: int

    def idle_frame(self, cycle: int) -> Frame:
        """Frame ``cycle`` of the looped reference video, mouth untouched."""
        ...

    async def render(self, pcm48k: np.ndarray, start_cycle: int) -> list[Frame]:
        """Lip-sync one frame per 40 ms of audio onto reference frames
        ``start_cycle``, ``start_cycle + 1``, ... so speech continues the same
        loop the idle animation is on."""
        ...


@dataclass
class Engines:
    vad: VADEngine
    stt: STTEngine
    llm: LLMEngine
    tts: TTSEngine
    avatar: AvatarEngine


async def complete(llm: LLMEngine, messages: list[dict[str, Any]], max_tokens: int | None = None) -> str:
    """Run a chat request to the end and return the text (no tools)."""
    parts: list[str] = []
    async for ev in llm.stream_chat(messages, None, max_tokens):
        if isinstance(ev, TextDelta):
            parts.append(ev.text)
    return "".join(parts).strip()
