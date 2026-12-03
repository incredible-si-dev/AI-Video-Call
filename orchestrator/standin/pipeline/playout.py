"""The real-time output timeline shared by the audio and video tracks.

Speech is queued as 40 ms ticks, each one a slice of audio plus the video frame
that belongs to it. The audio track pulls 20 ms at a time and is the clock; the
video track simply shows the frame of the tick being played. When nothing is
queued the timeline emits silence and the idle animation, so the avatar never
freezes and the two tracks cannot drift apart.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..audio import FRAME_SAMPLES, TICK_SAMPLES
from ..engines.base import AvatarEngine, Frame

_SILENCE = np.zeros(TICK_SAMPLES, dtype=np.int16)


@dataclass
class _Tick:
    pcm: np.ndarray
    frame: Frame
    cycle: int
    label: Any


class AVPlayout:
    def __init__(
        self,
        avatar: AvatarEngine,
        on_label: Callable[[Any], None] | None = None,
        on_audio: Callable[[np.ndarray], None] | None = None,
    ):
        self._avatar = avatar
        self._on_label = on_label  # called when the first tick of a new label starts playing
        self._on_audio = on_audio  # called with every 20 ms frame actually sent
        self._queue: deque[_Tick] = deque()
        self._cycle = 0  # reference-video frame the next idle tick shows
        self._pcm = _SILENCE
        self._frame = avatar.idle_frame(0)
        self._half = 0
        self._label: Any = None
        self._drained = asyncio.Event()
        self._drained.set()

    @property
    def is_speaking(self) -> bool:
        return bool(self._queue)

    @property
    def queued_ms(self) -> float:
        return len(self._queue) * 40.0

    def next_cycle(self) -> int:
        """Reference frame index the next pushed tick should be rendered onto."""
        return self._queue[-1].cycle + 1 if self._queue else self._cycle

    def push(self, pcm48k: np.ndarray, frames: list[Frame], start_cycle: int, label: Any) -> None:
        n = len(pcm48k) // TICK_SAMPLES
        if n == 0:
            return
        if len(frames) < n:
            raise ValueError(f"need {n} frames for {len(pcm48k)} samples, got {len(frames)}")
        for i in range(n):
            self._queue.append(
                _Tick(pcm48k[i * TICK_SAMPLES:(i + 1) * TICK_SAMPLES], frames[i], start_cycle + i, label)
            )
        self._drained.clear()

    def flush(self, keep: Callable[[Any], bool] | None = None) -> int:
        """Drop what has not been played yet, except ticks whose label ``keep``
        accepts. Returns the number of ticks dropped."""
        before = len(self._queue)
        if keep is None:
            self._queue.clear()
        else:
            self._queue = deque(t for t in self._queue if keep(t.label))
        self._label = None
        if not self._queue:
            self._drained.set()
        return before - len(self._queue)

    async def wait_drained(self) -> None:
        await self._drained.wait()

    def pull_audio(self) -> np.ndarray:
        """Next 20 ms of audio. Call once per 20 ms; this advances the timeline."""
        if self._half == 0:
            self._advance()
        out = self._pcm[self._half * FRAME_SAMPLES:(self._half + 1) * FRAME_SAMPLES]
        self._half ^= 1
        if self._on_audio:
            self._on_audio(out)
        return out

    def current_frame(self) -> Frame:
        return self._frame

    def _advance(self) -> None:
        if self._queue:
            tick = self._queue.popleft()
            self._pcm, self._frame = tick.pcm, tick.frame
            self._cycle = tick.cycle + 1
            if tick.label is not self._label:
                self._label = tick.label
                if self._on_label:
                    self._on_label(tick.label)
        else:
            self._pcm = _SILENCE
            self._frame = self._avatar.idle_frame(self._cycle)
            self._cycle += 1
            self._label = None
            self._drained.set()
