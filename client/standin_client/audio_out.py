"""Bot voice -> virtual microphone ("CABLE Input"), with a jitter buffer and an instant local mute gate."""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

import av
import numpy as np

log = logging.getLogger(__name__)

RATE = 48000
SOURCE_BOT = "bot"
SOURCE_MIC = "mic"  # takeover: the owner's real microphone


class JitterBuffer:
    """Mono int16 FIFO. Prebuffers ``target`` samples before playing, trims latency above ``max``."""

    def __init__(self, target_ms: int = 60, max_ms: int = 300, rate: int = RATE) -> None:
        self.target = rate * target_ms // 1000
        self.max = rate * max_ms // 1000
        self._buf = np.zeros(0, dtype=np.int16)
        self._playing = False
        self._lock = threading.Lock()
        self.dropped_samples = 0
        self.underruns = 0

    def __len__(self) -> int:
        return int(self._buf.size)

    def push(self, samples: np.ndarray) -> None:
        with self._lock:
            self._buf = np.concatenate((self._buf, samples.astype(np.int16, copy=False)))
            if self._buf.size > self.max:
                # Keep the newest `target` samples so latency cannot creep up.
                drop = self._buf.size - self.target
                self.dropped_samples += drop
                self._buf = self._buf[drop:]

    def pull(self, n: int) -> np.ndarray:
        with self._lock:
            if not self._playing:
                if self._buf.size >= self.target:
                    self._playing = True
                else:
                    return np.zeros(n, dtype=np.int16)
            if self._buf.size >= n:
                out, self._buf = self._buf[:n], self._buf[n:]
                return out
            # underrun: play what we have, then rebuffer
            out = np.zeros(n, dtype=np.int16)
            out[: self._buf.size] = self._buf
            self._buf = np.zeros(0, dtype=np.int16)
            self._playing = False
            self.underruns += 1
            return out

    def clear(self) -> None:
        with self._lock:
            self._buf = np.zeros(0, dtype=np.int16)
            self._playing = False


class OutputMixer:
    """Chooses what reaches the virtual mic: bot audio, the real mic (takeover) or silence.

    Pure and thread-safe; the sounddevice callback calls ``pull``.
    """

    def __init__(self, target_ms: int = 60, max_ms: int = 300) -> None:
        self.bot = JitterBuffer(target_ms, max_ms)
        self.mic = JitterBuffer(target_ms, max_ms)
        self._muted = False
        self._source = SOURCE_BOT

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def source(self) -> str:
        return self._source

    def set_muted(self, muted: bool) -> None:
        self._muted = muted  # takes effect on the very next pull
        if muted:
            self.bot.clear()

    def set_source(self, source: str) -> None:
        if source not in (SOURCE_BOT, SOURCE_MIC):
            raise ValueError(source)
        self._source = source
        self.bot.clear()
        self.mic.clear()

    def push_bot(self, samples: np.ndarray) -> None:
        if self._source == SOURCE_BOT and not self._muted:
            self.bot.push(samples)

    def push_mic(self, samples: np.ndarray) -> None:
        if self._source == SOURCE_MIC:
            self.mic.push(samples)

    def pull(self, n: int) -> np.ndarray:
        if self._source == SOURCE_MIC:
            return self.mic.pull(n)
        if self._muted:
            return np.zeros(n, dtype=np.int16)
        return self.bot.pull(n)


def find_output_device(sd: Any, substring: str) -> int:
    """Index of the output device whose name contains ``substring`` (MME preferred: it resamples for us)."""
    wanted = substring.strip().lower()
    apis = sd.query_hostapis()
    candidates = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0 and wanted in dev["name"].lower():
            api = apis[dev["hostapi"]]["name"]
            candidates.append((0 if "MME" in api else 1, idx))
    if not candidates:
        raise RuntimeError(f"no output device with {substring!r} in its name (is VB-Cable installed?)")
    return sorted(candidates)[0][1]


def find_input_device(sd: Any, substring: str) -> int:
    """Index of the input device whose name contains ``substring`` (MME preferred)."""
    wanted = substring.strip().lower()
    apis = sd.query_hostapis()
    candidates = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and wanted in dev["name"].lower():
            api = apis[dev["hostapi"]]["name"]
            candidates.append((0 if "MME" in api else 1, idx))
    if not candidates:
        raise RuntimeError(f"no input device with {substring!r} in its name")
    return sorted(candidates)[0][1]


class AudioOut:
    def __init__(
        self,
        device_substring: str = "CABLE Input",
        target_ms: int = 60,
        max_ms: int = 300,
        on_frame: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        self._device = device_substring
        self.mixer = OutputMixer(target_ms, max_ms)
        self.on_frame = on_frame  # called with each decoded downlink frame (int16 mono) before the buffer
        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        self._stream: Any = None

    def push(self, frame: av.AudioFrame) -> None:
        """Downlink frame from the peer connection (event-loop thread)."""
        for f in self._resampler.resample(frame):
            samples = f.to_ndarray().reshape(-1)
            if self.on_frame is not None:
                self.on_frame(samples)
            self.mixer.push_bot(samples)

    def feed_mic(self, samples: np.ndarray) -> None:
        self.mixer.push_mic(samples)

    def set_muted(self, muted: bool) -> None:
        self.mixer.set_muted(muted)

    def set_source(self, source: str) -> None:
        self.mixer.set_source(source)

    def start(self) -> None:
        import sounddevice as sd  # lazy: needs an audio stack

        index = find_output_device(sd, self._device)

        def callback(outdata, frames, time_info, status):  # PortAudio thread
            mono = self.mixer.pull(frames)
            outdata[:, 0] = mono
            outdata[:, 1] = mono

        self._stream = sd.OutputStream(
            samplerate=RATE, channels=2, dtype="int16", device=index, blocksize=960, callback=callback
        )
        self._stream.start()
        log.info("audio out on %s", sd.query_devices(index)["name"])

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
