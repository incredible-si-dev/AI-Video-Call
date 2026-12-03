"""WASAPI loopback of the speaker the call app plays to, as an aiortc audio track (48 kHz, 20 ms frames)."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from fractions import Fraction
from typing import Any, Deque, Optional

import av
import numpy as np
from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError

log = logging.getLogger(__name__)

OUT_RATE = 48000
FRAME_MS = 20
FRAME_SAMPLES = OUT_RATE * FRAME_MS // 1000  # 960


def silence_frame() -> av.AudioFrame:
    frame = av.AudioFrame.from_ndarray(np.zeros((1, FRAME_SAMPLES), dtype=np.int16), format="s16", layout="mono")
    frame.sample_rate = OUT_RATE
    return frame


class PcmFramer:
    """Interleaved int16 PCM at any rate/channel count -> mono 48 kHz 20 ms ``av.AudioFrame``s."""

    def __init__(self, in_rate: int, in_channels: int) -> None:
        self.in_rate = in_rate
        self.in_channels = max(1, in_channels)
        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=OUT_RATE, frame_size=FRAME_SAMPLES)
        self._in_pts = 0
        self._out_pts = 0

    def feed(self, data: bytes) -> list[av.AudioFrame]:
        samples = np.frombuffer(data, dtype=np.int16)
        ch = self.in_channels
        if ch > 1:
            usable = (samples.size // ch) * ch
            samples = samples[:usable].reshape(-1, ch).mean(axis=1).astype(np.int16)
        if samples.size == 0:
            return []
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.in_rate
        frame.pts = self._in_pts
        frame.time_base = Fraction(1, self.in_rate)
        self._in_pts += samples.size
        out = self._resampler.resample(frame)
        for f in out:
            f.pts = self._out_pts
            f.time_base = Fraction(1, OUT_RATE)
            self._out_pts += f.samples
        return list(out)


class FrameQueue:
    """Bounded FIFO that silently drops the oldest frame when full."""

    def __init__(self, maxlen: int = 15) -> None:
        self._frames: Deque[av.AudioFrame] = deque(maxlen=maxlen)
        self.dropped = 0

    def push(self, frame: av.AudioFrame) -> None:
        if len(self._frames) == self._frames.maxlen:
            self.dropped += 1
        self._frames.append(frame)

    def pop(self) -> Optional[av.AudioFrame]:
        return self._frames.popleft() if self._frames else None

    def __len__(self) -> int:
        return len(self._frames)


class LoopbackAudioTrack(MediaStreamTrack):
    """Emits one 20 ms frame per 20 ms of wall-clock time; silence when nothing was captured.

    (WASAPI loopback delivers no data while nothing is playing, so the track must pace itself.)
    """

    kind = "audio"

    def __init__(self, maxlen: int = 15) -> None:
        super().__init__()
        self.queue = FrameQueue(maxlen)
        self._start: Optional[float] = None
        self._pts = 0

    def push_frames(self, frames: list[av.AudioFrame]) -> None:
        for f in frames:
            self.queue.push(f)

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        if self._start is None:
            self._start = time.time()
        else:
            wait = self._start + self._pts / OUT_RATE - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
        frame = self.queue.pop() or silence_frame()
        frame.pts = self._pts
        frame.time_base = Fraction(1, OUT_RATE)
        self._pts += FRAME_SAMPLES
        return frame


def pick_loopback_device(pa: Any, substring: str) -> dict:
    """Choose the WASAPI loopback device: name substring match, else the default output's loopback."""
    wanted = substring.strip().lower()
    loopbacks = list(pa.get_loopback_device_info_generator())
    if not loopbacks:
        raise RuntimeError("no WASAPI loopback devices found")
    if wanted:
        for dev in loopbacks:
            if wanted in dev["name"].lower():
                return dev
        names = ", ".join(d["name"] for d in loopbacks)
        raise RuntimeError(f"no loopback device matching {substring!r}; available: {names}")
    wasapi = pa.get_host_api_info_by_type(__import__("pyaudiowpatch").paWASAPI)
    default = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
    for dev in loopbacks:
        if dev["name"].startswith(default["name"]):
            return dev
    return loopbacks[0]


class LoopbackCapture:
    """Owns the PyAudioWPatch stream; its callback runs on a PortAudio thread."""

    def __init__(self, device_substring: str, loop: asyncio.AbstractEventLoop, track: LoopbackAudioTrack) -> None:
        self._substring = device_substring
        self._loop = loop
        self._track = track
        self._pa: Any = None
        self._stream: Any = None
        self._framer: Optional[PcmFramer] = None
        self.device_name = ""

    def start(self) -> None:
        import pyaudiowpatch as pyaudio  # lazy: needs Windows audio

        self._pa = pyaudio.PyAudio()
        try:
            dev = pick_loopback_device(self._pa, self._substring)
            rate = int(dev["defaultSampleRate"])
            channels = int(dev["maxInputChannels"])
            self._framer = PcmFramer(rate, channels)
            self.device_name = dev["name"]

            def callback(in_data, frame_count, time_info, status):  # PortAudio thread
                try:
                    self._loop.call_soon_threadsafe(self._on_data, in_data)
                except RuntimeError:  # loop closed during shutdown
                    pass
                return (None, pyaudio.paContinue)

            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                frames_per_buffer=max(1, rate // 50),
                input=True,
                input_device_index=dev["index"],
                stream_callback=callback,
            )
            log.info("loopback capture on %r (%d Hz, %d ch)", dev["name"], rate, channels)
        except Exception:
            self.stop()
            raise

    def _on_data(self, data: bytes) -> None:  # event-loop thread
        if self._framer is not None:
            self._track.push_frames(self._framer.feed(data))

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        pa, self._pa = self._pa, None
        try:
            if stream is not None:
                stream.stop_stream()
                stream.close()
        finally:
            if pa is not None:
                pa.terminate()
