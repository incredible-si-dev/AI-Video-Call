"""What a call leaves behind: the transcript and the per-turn timings."""
from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class Line:
    t: float  # seconds since the call started
    wall: str  # ISO timestamp, UTC
    role: str  # "participant" | "bot"
    text: str
    kind: str = "speech"  # bot lines: reply | disclosure | decline
    interrupted: bool = False


class Transcript:
    def __init__(self) -> None:
        self.started = time.time()
        self.lines: list[Line] = []

    def add(self, role: str, text: str, kind: str = "speech", interrupted: bool = False) -> Line:
        now = time.time()
        line = Line(
            t=round(now - self.started, 2),
            wall=datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
            role=role, text=text.strip(), kind=kind, interrupted=interrupted,
        )
        self.lines.append(line)
        return line

    def recent_bot_text(self, seconds: float = 15.0) -> str:
        cutoff = time.time() - self.started - seconds
        return " ".join(l.text for l in self.lines if l.role == "bot" and l.t >= cutoff)

    def to_json(self) -> list[dict[str, Any]]:
        return [asdict(l) for l in self.lines]

    def to_markdown(self, bot_label: str = "Stand-in") -> str:
        out = []
        for l in self.lines:
            m, s = divmod(int(l.t), 60)
            who = bot_label if l.role == "bot" else "Participant"
            cut = " [interrupted]" if l.interrupted else ""
            out.append(f"[{m:02d}:{s:02d}] {who}: {l.text}{cut}")
        return "\n".join(out)


# Stage boundaries in pipeline order; each stage is the time since the previous mark.
_MARKS = ("speech_end", "eos_detected", "stt_done", "llm_first_token", "first_sentence",
          "tts_first_chunk", "avatar_first_frame", "first_audio")
_STAGE_NAMES = {
    "eos_detected": "vad_wait",
    "stt_done": "stt",
    "llm_first_token": "llm_first_token",
    "first_sentence": "llm_first_sentence",
    "tts_first_chunk": "tts",
    "avatar_first_frame": "avatar",
    "first_audio": "playout",
}


@dataclass
class TurnMetrics:
    turn: int
    marks: dict[str, float] = field(default_factory=dict)
    used_tools: list[str] = field(default_factory=list)
    first_audio_kind: str = ""  # reply | filler | disclosure | decline
    client_ms: float | None = None  # as measured at the client

    def mark(self, name: str, t: float) -> None:
        self.marks.setdefault(name, t)

    @property
    def eos_to_audio_ms(self) -> float | None:
        if "speech_end" in self.marks and "first_audio" in self.marks:
            return round((self.marks["first_audio"] - self.marks["speech_end"]) * 1000, 1)
        return None

    def stages(self) -> dict[str, float]:
        out: dict[str, float] = {}
        prev: float | None = None
        for name in _MARKS:
            t = self.marks.get(name)
            if t is None:
                continue
            if prev is not None and name in _STAGE_NAMES:
                out[_STAGE_NAMES[name]] = round((t - prev) * 1000, 1)
            prev = t
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"turn": self.turn, "stages": self.stages(), "eos_to_audio_ms": self.eos_to_audio_ms,
                "client_ms": self.client_ms, "used_tools": self.used_tools,
                "first_audio_kind": self.first_audio_kind}


def latency_stats(values: list[float]) -> dict[str, float | int]:
    """Median and p90, the two figures the acceptance test reports."""
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, max(0, -(-len(ordered) * 9 // 10) - 1))]
    return {"count": len(ordered), "median_ms": round(statistics.median(ordered), 1), "p90_ms": round(p90, 1)}
