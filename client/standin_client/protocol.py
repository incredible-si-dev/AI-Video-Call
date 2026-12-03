"""Control-channel messages and the clock/latency maths from docs/protocol.md section 2."""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Optional

import numpy as np


def now_ms() -> float:
    return time.time() * 1000.0


# --- builders (client -> server) -------------------------------------------------------------

def start() -> dict:
    return {"type": "start"}


def stop() -> dict:
    return {"type": "stop"}


def mute(on: bool) -> dict:
    return {"type": "mute", "on": bool(on)}


def takeover(on: bool) -> dict:
    return {"type": "takeover", "on": bool(on)}


def redisclose() -> dict:
    return {"type": "redisclose"}


def ping(t0: float) -> dict:
    return {"type": "ping", "t0": t0}


def client_latency(turn: int, ms: float) -> dict:
    return {"type": "client_latency", "turn": int(turn), "ms": round(float(ms), 1)}


def dumps(msg: dict) -> str:
    return json.dumps(msg, separators=(",", ":"))


def parse_message(raw: Any) -> Optional[dict]:
    """Parse a server message; None unless it is a JSON object with a string ``type``."""
    if not isinstance(raw, str):
        return None
    try:
        msg = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        return None
    return msg


# --- clock offset ----------------------------------------------------------------------------

@dataclass(frozen=True)
class ClockSample:
    offset: float  # server clock minus client clock, ms
    rtt: float


class ClockSync:
    """offset = t1 - (t0 + t3) / 2; keep the lowest-round-trip sample of the last eight."""

    WINDOW = 8

    def __init__(self) -> None:
        self._samples: Deque[ClockSample] = deque(maxlen=self.WINDOW)

    def add_sample(self, t0: float, t1: float, t3: float) -> ClockSample:
        sample = ClockSample(offset=t1 - (t0 + t3) / 2.0, rtt=t3 - t0)
        self._samples.append(sample)
        return sample

    @property
    def best(self) -> Optional[ClockSample]:
        if not self._samples:
            return None
        return min(self._samples, key=lambda s: s.rtt)

    @property
    def offset(self) -> Optional[float]:
        best = self.best
        return None if best is None else best.offset

    def __len__(self) -> int:
        return len(self._samples)


# --- client-side latency ---------------------------------------------------------------------

SILENCE_RMS = 0.01  # normalised full scale; roughly -40 dBFS


def pcm_rms(samples: np.ndarray) -> float:
    """RMS of int16 (or float in -1..1) samples, normalised to 0..1."""
    if samples.size == 0:
        return 0.0
    x = samples.astype(np.float64)
    if samples.dtype.kind in "iu":
        x /= 32768.0
    return float(np.sqrt(np.mean(x * x)))


@dataclass(frozen=True)
class LatencyReport:
    turn: int
    ms: float


class LatencyMeter:
    """Arm on ``turn_eos``; the first loud downlink frame afterwards yields one report."""

    def __init__(
        self,
        clock: ClockSync,
        on_report: Optional[Callable[[LatencyReport], None]] = None,
        threshold: float = SILENCE_RMS,
        now: Callable[[], float] = now_ms,
    ) -> None:
        self._clock = clock
        self._on_report = on_report
        self._threshold = threshold
        self._now = now
        self._armed: Optional[tuple[int, float]] = None

    @property
    def armed(self) -> bool:
        return self._armed is not None

    def on_turn_eos(self, turn: int, t_server_ms: float) -> None:
        self._armed = (int(turn), float(t_server_ms))

    def feed(self, samples: np.ndarray) -> Optional[LatencyReport]:
        """Call with every decoded downlink frame (int16 mono samples)."""
        if self._armed is None:
            return None
        if pcm_rms(samples) < self._threshold:
            return None
        offset = self._clock.offset
        if offset is None:
            return None  # no clock sync yet; stay armed
        turn, t_eos = self._armed
        self._armed = None
        report = LatencyReport(turn=turn, ms=(self._now() + offset) - t_eos)
        if self._on_report is not None:
            self._on_report(report)
        return report
