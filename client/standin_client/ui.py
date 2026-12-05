"""Small tkinter status window. Runs on the main thread; it polls ClientState (no cross-thread Tk calls)."""
from __future__ import annotations

from typing import Any, Callable, Optional

from .state import ClientState


def _fmt_ms(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.0f} ms"


class StatusWindow:
    POLL_MS = 250

    def __init__(self, state: ClientState, actions: Any, on_close: Callable[[], None]) -> None:
        """``actions`` has start_bot / stop_bot / toggle_mute / toggle_takeover / redisclose / sync_pc_now (thread-safe)."""
        import tkinter as tk  # lazy
        from tkinter import ttk

        self._state = state
        self._on_close = on_close
        self.root = tk.Tk()
        self.root.title("AI stand-in")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

        frame = ttk.Frame(self.root, padding=12)
        frame.grid(sticky="nsew")
        self._vars: dict[str, Any] = {}
        rows = [
            ("server", "Server"),
            ("connection", "Connection"),
            ("bot", "Bot"),
            ("muted", "Muted"),
            ("takeover", "Takeover"),
            ("last", "Latency (last turn)"),
            ("median", "Latency median"),
            ("p90", "Latency p90"),
            ("stages", "Server stages"),
            ("pc_sync", "PC folders"),
        ]
        for r, (key, label) in enumerate(rows):
            ttk.Label(frame, text=label + ":").grid(row=r, column=0, sticky="w", padx=(0, 10))
            var = tk.StringVar(value="-")
            self._vars[key] = var
            ttk.Label(frame, textvariable=var, wraplength=360, justify="left").grid(row=r, column=1, sticky="w")
        self._error = tk.StringVar(value="")
        tk.Label(frame, textvariable=self._error, fg="#b00020", wraplength=420, justify="left").grid(
            row=len(rows), column=0, columnspan=2, sticky="w", pady=(6, 0)
        )

        buttons = ttk.Frame(frame)
        buttons.grid(row=len(rows) + 1, column=0, columnspan=2, pady=(10, 0), sticky="w")
        for text, fn in (
            ("Start bot", actions.start_bot),
            ("Stop bot", actions.stop_bot),
            ("Mute", actions.toggle_mute),
            ("Takeover", actions.toggle_takeover),
            ("Re-disclose", actions.redisclose),
        ):
            ttk.Button(buttons, text=text, command=fn).pack(side="left", padx=3)
        self._sync_button = ttk.Button(buttons, text="Sync PC folders", command=actions.sync_pc_now)
        self._sync_button.pack(side="left", padx=3)

        self._refresh()

    def _refresh(self) -> None:
        s = self._state.snapshot()
        self._vars["server"].set(s["server"] or "-")
        self._vars["connection"].set(s["connection"])
        bot = s["bot_state"] + ("" if s["bot_started"] else " (not started)")
        self._vars["bot"].set(bot)
        self._vars["muted"].set("YES" if s["muted"] else "no")
        self._vars["takeover"].set("YES (you are live)" if s["takeover"] else "no")
        self._vars["last"].set(_fmt_ms(s["last_ms"]))
        self._vars["median"].set(_fmt_ms(s["median_ms"]))
        self._vars["p90"].set(_fmt_ms(s["p90_ms"]))
        stages = ", ".join(f"{k} {v:.0f}" for k, v in s["stages"].items() if isinstance(v, (int, float)))
        if s["eos_to_audio_ms"] is not None:
            stages = (stages + "; " if stages else "") + f"eos-to-audio {s['eos_to_audio_ms']:.0f}"
        self._vars["stages"].set(stages or "-")
        self._vars["pc_sync"].set("syncing..." if s["pc_syncing"] else s["pc_sync"])
        self._sync_button.state(["disabled"] if s["pc_syncing"] else ["!disabled"])
        self._error.set(s["error"])
        self.root.after(self.POLL_MS, self._refresh)

    def _close(self) -> None:
        self._on_close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
