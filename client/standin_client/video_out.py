"""Avatar frames -> OBS Virtual Camera (pyvirtualcam, backend "obs")."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

MODE_BOT = "bot"
MODE_TAKEOVER = "takeover"  # the owner's real webcam (or the dark frame if none)


def dark_frame(width: int, height: int) -> np.ndarray:
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = (16, 16, 20)
    return frame


class FrameSelector:
    """Decides which frame goes out next. Pure and thread-safe.

    Dark before the first frame and whenever not connected; the last avatar frame is held through
    gaps shorter than ``hold_s``.
    """

    def __init__(self, hold_s: float = 2.0, now: Callable[[], float] = time.monotonic) -> None:
        self._hold_s = hold_s
        self._now = now
        self._lock = threading.Lock()
        self._mode = MODE_BOT
        self._connected = False
        self._bot: Optional[np.ndarray] = None
        self._bot_t = 0.0
        self._cam: Optional[np.ndarray] = None
        self._cam_t = 0.0

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in (MODE_BOT, MODE_TAKEOVER):
            raise ValueError(mode)
        with self._lock:
            self._mode = mode
            self._bot = None
            self._cam = None

    def set_connected(self, connected: bool) -> None:
        with self._lock:
            self._connected = connected

    def push_bot(self, frame: np.ndarray) -> None:
        with self._lock:
            if self._mode == MODE_BOT:
                self._bot, self._bot_t = frame, self._now()

    def push_webcam(self, frame: np.ndarray) -> None:
        with self._lock:
            if self._mode == MODE_TAKEOVER:
                self._cam, self._cam_t = frame, self._now()

    def current(self) -> Optional[np.ndarray]:
        """The frame to show, or None meaning "the dark frame"."""
        with self._lock:
            now = self._now()
            if self._mode == MODE_TAKEOVER:
                return self._cam if self._cam is not None and now - self._cam_t <= self._hold_s else None
            if not self._connected or self._bot is None or now - self._bot_t > self._hold_s:
                return None
            return self._bot


class VideoOut:
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 25) -> None:
        self.width, self.height, self.fps = width, height, fps
        self.selector = FrameSelector()
        self._dark = dark_frame(width, height)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cache_src: Optional[np.ndarray] = None
        self._cache_out: Optional[np.ndarray] = None

    @property
    def accepting_bot(self) -> bool:
        return self.selector.mode == MODE_BOT

    def push_bot_frame(self, rgb: np.ndarray) -> None:
        self.selector.push_bot(rgb)

    def push_webcam_frame(self, rgb: np.ndarray) -> None:
        self.selector.push_webcam(rgb)

    def set_connected(self, connected: bool) -> None:
        self.selector.set_connected(connected)

    def set_mode(self, mode: str) -> None:
        self.selector.set_mode(mode)

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[0] == self.height and frame.shape[1] == self.width:
            return frame
        if frame is self._cache_src and self._cache_out is not None:
            return self._cache_out
        import cv2  # lazy

        out = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        self._cache_src, self._cache_out = frame, out
        return out

    def start(self) -> None:
        import pyvirtualcam  # lazy: needs OBS Virtual Camera

        cam = pyvirtualcam.Camera(
            width=self.width, height=self.height, fps=self.fps, fmt=pyvirtualcam.PixelFormat.RGB, backend="obs"
        )
        log.info("virtual camera: %s", cam.device)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(cam,), name="video-out", daemon=True)
        self._thread.start()

    def _run(self, cam: Any) -> None:
        try:
            while not self._stop.is_set():
                frame = self.selector.current()
                cam.send(self._dark if frame is None else self._fit(frame))
                cam.sleep_until_next_frame()
        except Exception:
            log.exception("virtual camera loop stopped")
        finally:
            cam.close()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)
