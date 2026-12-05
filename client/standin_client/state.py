"""One observable model of the client that the UI renders. Thread-safe."""
from __future__ import annotations

import math
import statistics
import threading
from collections import deque
from typing import Any, Callable, Deque, Optional

CONNECTION_STATES = ("connected", "reconnecting", "disconnected")


class LatencyStats:
    """Rolling window of client-measured end-to-end latencies (ms)."""

    def __init__(self, window: int = 200) -> None:
        self._values: Deque[float] = deque(maxlen=window)

    def add(self, ms: float) -> None:
        self._values.append(float(ms))

    @property
    def last(self) -> Optional[float]:
        return self._values[-1] if self._values else None

    @property
    def median(self) -> Optional[float]:
        return statistics.median(self._values) if self._values else None

    @property
    def p90(self) -> Optional[float]:
        if not self._values:
            return None
        ordered = sorted(self._values)
        return ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)]  # nearest rank


class ClientState:
    _FIELDS = {
        "connection": "disconnected",
        "bot_state": "idle",
        "bot_started": False,
        "muted": False,
        "takeover": False,
        "error": "",
        "server": "",           # server host for display (never the token)
        "pc_sync": "not run yet",
        "pc_syncing": False,
        "stages": {},           # latest server `metrics` stage timings (ms)
        "eos_to_audio_ms": None,
        "metrics_turn": None,
        "last_ms": None,
        "median_ms": None,
        "p90_ms": None,
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, Any] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self._FIELDS.items()}
        self._listeners: list[Callable[[dict], None]] = []
        self._latency = LatencyStats()

    def subscribe(self, listener: Callable[[dict], None]) -> None:
        """``listener(changed)`` is called (on the thread that changed the state) with the changed fields."""
        self._listeners.append(listener)

    def update(self, **changes: Any) -> dict:
        for key in changes:
            if key not in self._FIELDS:
                raise KeyError(key)
        with self._lock:
            changed = {k: v for k, v in changes.items() if self._values[k] != v}
            self._values.update(changed)
        if changed:
            for listener in list(self._listeners):
                try:
                    listener(dict(changed))
                except Exception:  # a broken listener must not break the client
                    pass
        return changed

    def snapshot(self) -> dict:
        with self._lock:
            snap = dict(self._values)
        snap["stages"] = dict(snap["stages"])
        return snap

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            return self._values[key]

    # --- transitions -------------------------------------------------------------------------

    def set_connection(self, value: str) -> None:
        if value not in CONNECTION_STATES:
            raise ValueError(value)
        changes: dict[str, Any] = {"connection": value}
        if value != "connected":
            changes["bot_state"] = "idle"
        self.update(**changes)

    def toggle_muted(self) -> bool:
        with self._lock:
            new = not self._values["muted"]
        self.update(muted=new)
        return new

    def toggle_takeover(self) -> bool:
        with self._lock:
            new = not self._values["takeover"]
        self.update(takeover=new)
        return new

    def add_latency(self, ms: float) -> None:
        self._latency.add(ms)
        self.update(last_ms=self._latency.last, median_ms=self._latency.median, p90_ms=self._latency.p90)

    def apply_server_message(self, msg: dict) -> None:
        """Fold a server `state` / `metrics` / `error` / `session` message into the model."""
        kind = msg.get("type")
        if kind == "state":
            state = msg.get("state")
            if isinstance(state, str):
                changes: dict[str, Any] = {"bot_state": state}
                if state != "error":
                    changes["error"] = ""
                self.update(**changes)
        elif kind == "metrics":
            stages = msg.get("stages")
            self.update(
                stages=dict(stages) if isinstance(stages, dict) else {},
                eos_to_audio_ms=msg.get("eos_to_audio_ms"),
                metrics_turn=msg.get("turn"),
            )
        elif kind == "error":
            self.update(error=str(msg.get("message", "error")))
