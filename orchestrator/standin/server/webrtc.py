"""WebRTC plumbing: two outgoing tracks fed by the playout timeline, one incoming
audio track fed to the session."""
from __future__ import annotations

import asyncio
import fractions
import time
from typing import Callable

import numpy as np
from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler, VideoFrame

from ..audio import FPS, FRAME_SAMPLES, IN_RATE, OUT_RATE

_VIDEO_CLOCK = 90_000


class BotAudioTrack(MediaStreamTrack):
    """Pulls 20 ms of audio from ``source`` on a fixed schedule. This pull is
    what moves the playout timeline forward."""

    kind = "audio"

    def __init__(self, source: Callable[[], np.ndarray]):
        super().__init__()
        self._source = source
        self._start: float | None = None
        self._pts = 0

    async def recv(self) -> AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._pts += FRAME_SAMPLES
            wait = self._start + self._pts / OUT_RATE - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        pcm = np.ascontiguousarray(self._source(), dtype=np.int16)
        frame = AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = OUT_RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, OUT_RATE)
        return frame


class BotVideoTrack(MediaStreamTrack):
    """Shows whatever frame the timeline is on, 25 times a second."""

    kind = "video"

    def __init__(self, source: Callable[[], np.ndarray]):
        super().__init__()
        self._source = source
        self._start: float | None = None
        self._n = 0

    async def recv(self) -> VideoFrame:
        if self.readyState != "live":
            raise MediaStreamError
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._n += 1
            wait = self._start + self._n / FPS - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        frame = VideoFrame.from_ndarray(np.ascontiguousarray(self._source()), format="rgb24")
        frame.pts = self._n * (_VIDEO_CLOCK // FPS)
        frame.time_base = fractions.Fraction(1, _VIDEO_CLOCK)
        return frame


async def read_call_audio(track: MediaStreamTrack, sink: Callable[[np.ndarray], None]) -> None:
    """Decode the incoming call audio to 16 kHz mono and pass it on until the track ends."""
    resampler = AudioResampler(format="s16", layout="mono", rate=IN_RATE)
    while True:
        try:
            frame = await track.recv()
        except MediaStreamError:
            return
        for out in resampler.resample(frame):
            sink(out.to_ndarray().reshape(-1))
