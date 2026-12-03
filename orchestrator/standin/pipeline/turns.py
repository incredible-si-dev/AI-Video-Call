"""Turn-taking: when a participant starts and stops speaking, and whether
"speech" heard while the bot talks is just the bot's own voice coming back."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..audio import EMPTY, IN_RATE
from ..config import TurnConfig
from ..engines.base import VADEngine


@dataclass
class TurnEvent:
    kind: str  # "start" | "end"
    turn_id: int
    t: float  # when the event was detected
    speech_end_t: float = 0.0  # "end": when the last speech was heard (before the silence wait)
    audio: np.ndarray | None = None  # "end": the whole utterance, 16 kHz


class TurnDetector:
    """Runs the VAD over incoming audio and reports utterance boundaries.

    Timing is counted in samples, so it behaves the same in real time and when
    a test feeds audio as fast as it can.
    """

    ONSET_GAP_MS = 100.0

    def __init__(self, vad: VADEngine, cfg: TurnConfig):
        self.vad = vad
        self.cfg = cfg
        self._win = vad.window_samples
        self._win_ms = self._win * 1000.0 / IN_RATE
        self._buf = EMPTY
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, int(cfg.pre_roll_ms / self._win_ms)))
        self._onset: list[np.ndarray] = []
        self._onset_speech_ms = 0.0
        self._onset_gap_ms = 0.0
        self._audio: list[np.ndarray] = []
        self._active = False
        self._silence_ms = 0.0
        self._last_speech_t = 0.0
        self._turn_id = 0

    @property
    def active(self) -> bool:
        return self._active

    def active_audio(self) -> np.ndarray:
        """Audio of the utterance in progress (empty when nobody is speaking)."""
        return np.concatenate(self._audio) if self._active and self._audio else EMPTY

    def reset(self) -> None:
        self._buf = EMPTY
        self._preroll.clear()
        self._onset, self._audio = [], []
        self._onset_speech_ms = self._onset_gap_ms = 0.0
        self._active = False
        self._silence_ms = 0.0
        self.vad.reset()

    def feed(self, pcm16k: np.ndarray, now: float) -> list[TurnEvent]:
        """``now`` is the time the last sample of ``pcm16k`` arrived."""
        self._buf = np.concatenate([self._buf, pcm16k]) if len(self._buf) else pcm16k
        events: list[TurnEvent] = []
        total, offset = len(self._buf), 0
        while total - offset >= self._win:
            window = self._buf[offset:offset + self._win]
            offset += self._win
            self._step(window, now - (total - offset) / IN_RATE, events)
        self._buf = self._buf[offset:]
        return events

    def _step(self, window: np.ndarray, t: float, events: list[TurnEvent]) -> None:
        speech = self.vad.speech_prob(window) >= self.cfg.vad_threshold
        if not self._active:
            if not speech:
                # A dip between syllables does not restart the count; a real gap does.
                self._onset_gap_ms += self._win_ms
                if self._onset and self._onset_gap_ms <= self.ONSET_GAP_MS:
                    self._onset.append(window)
                    return
                self._preroll.extend(self._onset)
                self._onset = []
                self._onset_speech_ms = 0.0
                self._preroll.append(window)
                return
            self._onset.append(window)
            self._onset_speech_ms += self._win_ms
            self._onset_gap_ms = 0.0
            if self._onset_speech_ms < self.cfg.min_speech_ms:
                return
            self._active = True
            self._turn_id += 1
            self._audio = list(self._preroll) + self._onset
            self._preroll.clear()
            self._onset = []
            self._onset_speech_ms = 0.0
            self._silence_ms = 0.0
            self._last_speech_t = t
            events.append(TurnEvent("start", self._turn_id, t))
            return

        self._audio.append(window)
        if speech:
            self._silence_ms = 0.0
            self._last_speech_t = t
        else:
            self._silence_ms += self._win_ms
        too_long = len(self._audio) * self._win_ms >= self.cfg.max_turn_s * 1000
        if self._silence_ms >= self.cfg.end_silence_ms or too_long:
            # Keep a little of the trailing silence; STT does better with it than with a hard cut.
            drop = max(0, int((self._silence_ms - 150) / self._win_ms))
            kept = self._audio[:len(self._audio) - drop] if drop else self._audio
            events.append(TurnEvent("end", self._turn_id, t, self._last_speech_t, np.concatenate(kept)))
            self._active = False
            self._audio = []
            self._silence_ms = 0.0


class EchoGate:
    """Recognises the bot's own voice in the incoming call audio.

    Other participants' apps sometimes leak the bot's voice back. The gate keeps
    the last few seconds of what the bot played and compares incoming audio with
    it by spectral shape (which harmonics are present, frame by frame), which
    survives the volume change, filtering and codec passes an echo goes through.

    A short stretch of audio matched against every possible delay gives too many
    chance matches to be trusted, so the gate works in two steps. ``learn`` takes
    a long stretch (a second or more), where a match is unambiguous, and records
    the delay the echo comes back with. ``is_echo`` then judges short stretches
    at that delay only, which is what makes a decision within a few hundred
    milliseconds reliable. Until a delay has been learned there is no known
    echo path and nothing is treated as echo.
    """

    FRAME = 1024  # 64 ms window: fine enough to separate a voice's harmonics
    HOP = 320  # 20 ms step
    MIN_ACTIVE = 8  # frames with sound needed before judging anything
    LEARN_MIN_ACTIVE = 25  # about half a second of sound needed to learn a delay
    TOLERANCE = 5  # frames (100 ms) of delay jitter allowed around the learned delay

    def __init__(self, cfg: TurnConfig):
        self.threshold = cfg.echo_threshold
        self._keep = int((cfg.echo_max_delay_ms + 3000) * IN_RATE / 1000)
        self._ref = EMPTY
        self._since_voice = 10**9  # samples since the bot last made a sound
        self._delay: int | None = None  # learned echo delay, in frames
        self._window = np.hanning(self.FRAME).astype(np.float32)
        freqs = np.fft.rfftfreq(self.FRAME, 1 / IN_RATE)
        self._bins = (freqs >= 200) & (freqs < 4000)

    @property
    def delay_ms(self) -> float | None:
        """Delay the bot's voice comes back with, once an echo has been seen."""
        return None if self._delay is None else self._delay * self.HOP * 1000.0 / IN_RATE

    def add_reference(self, pcm16k: np.ndarray) -> None:
        """Called with everything sent to the call, silence included, in real time."""
        if len(pcm16k) == 0:
            return
        self._ref = np.concatenate([self._ref, pcm16k])[-self._keep:]
        if np.any(np.abs(pcm16k) > 200):
            self._since_voice = 0
        else:
            self._since_voice += len(pcm16k)

    def recently_active(self, tail_ms: float) -> bool:
        """True if the bot made a sound within the last ``tail_ms``."""
        return self._since_voice <= tail_ms * IN_RATE / 1000

    def _features(self, pcm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per 20 ms frame: the spectral shape as a unit vector (so loudness
        plays no part) and whether the frame holds sound at all."""
        if len(pcm) < self.FRAME:
            return np.zeros((0, int(self._bins.sum())), dtype=np.float32), np.zeros(0, dtype=np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(pcm.astype(np.float32) / 32768.0, self.FRAME)[::self.HOP]
        power = (np.abs(np.fft.rfft(frames * self._window, axis=1)) ** 2)[:, self._bins]
        total = power.sum(axis=1)
        active = (total > max(float(total.max()) * 1e-3, 1e-9)).astype(np.float32)
        logs = np.log(power + power.max(axis=1, keepdims=True) * 1e-2 + 1e-12)
        shape = logs - logs.mean(axis=1, keepdims=True)
        shape = shape / (np.linalg.norm(shape, axis=1, keepdims=True) + 1e-9) * active[:, None]
        return shape.astype(np.float32), active

    def _match(self, mic: np.ndarray, min_active: int) -> np.ndarray | None:
        """Similarity of ``mic`` to the reference at every delay. Index 0 is
        "no delay" (the newest reference audio), index k is k frames earlier.
        ``mic`` must end at the present moment, as the reference does."""
        m, m_on = self._features(mic)
        r, r_on = self._features(self._ref)
        n = len(m)
        if len(r) < n or m_on.sum() < min_active:
            return None
        # Within each stretch, remove the average spectrum of its sounding frames:
        # what is left is how each moment differs from that voice's average.
        m = (m - m.sum(axis=0) / m_on.sum()) * m_on[:, None]
        m_norm = float(np.linalg.norm(m))
        if m_norm < 1e-6:
            return None
        view = np.lib.stride_tricks.sliding_window_view
        windows = view(r, n, axis=0).transpose(0, 2, 1)  # (positions, n, bins)
        on = view(r_on, n)
        counts = on.sum(axis=1)
        means = windows.sum(axis=1) / np.maximum(counts, 1.0)[:, None]
        windows = (windows - means[:, None, :]) * on[:, :, None]
        norms = np.linalg.norm(windows.reshape(len(windows), -1), axis=1)
        scores = np.tensordot(windows, m, axes=([1, 2], [0, 1])) / (np.maximum(norms, 1e-6) * m_norm)
        scores[counts < min_active] = 0.0
        return scores[::-1]

    def learn(self, mic_tail: np.ndarray) -> bool:
        """Look for the bot's voice in the last second or more of incoming audio.
        Returns True, and remembers the delay, if it is there."""
        scores = self._match(mic_tail, self.LEARN_MIN_ACTIVE)
        if scores is None:
            return False
        best = int(np.argmax(scores))
        if scores[best] < self.threshold:
            return False
        self._delay = best
        return True

    def similarity(self, mic: np.ndarray) -> float:
        """Match (0..1) between ``mic`` and what the bot played, at the learned delay."""
        if self._delay is None:
            return 0.0
        scores = self._match(mic, self.MIN_ACTIVE)
        if scores is None:
            return 0.0
        lo, hi = max(0, self._delay - self.TOLERANCE), self._delay + self.TOLERANCE + 1
        return float(scores[lo:hi].max()) if lo < len(scores) else 0.0

    def is_echo(self, mic: np.ndarray) -> bool:
        return self.similarity(mic) >= self.threshold


def text_is_echo(heard: str, bot_said: str, min_words: int = 3, overlap: float = 0.7) -> bool:
    """Second line of defence: the "utterance" is mostly words the bot just said."""
    heard_words = re.findall(r"[a-z0-9']+", heard.lower())
    if len(heard_words) < min_words:
        return False
    said = set(re.findall(r"[a-z0-9']+", bot_said.lower()))
    if not said:
        return False
    return sum(w in said for w in heard_words) / len(heard_words) >= overlap
