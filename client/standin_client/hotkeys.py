"""Global hotkeys via pynput. Callbacks run on pynput's thread; keep them short and thread-safe."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional


class HotkeyManager:
    def __init__(self, bindings: Mapping[str, Callable[[], None]]) -> None:
        """``bindings`` maps a pynput hotkey string such as ``<ctrl>+<alt>+m`` to a callback."""
        self._bindings = dict(bindings)
        self._listener: Optional[Any] = None

    def start(self) -> None:
        from pynput import keyboard  # lazy

        self._listener = keyboard.GlobalHotKeys(self._bindings)  # ValueError on a bad hotkey string
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.stop()
