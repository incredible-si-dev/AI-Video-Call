"""Takeover: the owner's real mic -> CABLE Input and real webcam -> virtual camera, so no device switching."""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

import numpy as np

from . import protocol
from .audio_out import RATE, SOURCE_BOT, SOURCE_MIC, AudioOut, find_input_device
from .config import TakeoverConfig
from .state import ClientState
from .video_out import MODE_BOT, MODE_TAKEOVER, VideoOut

log = logging.getLogger(__name__)


class MicPassthrough:
    def __init__(self, device_substring: str, audio_out: AudioOut) -> None:
        self._device = device_substring
        self._audio_out = audio_out
        self._stream: Any = None

    def start(self) -> None:
        import sounddevice as sd  # lazy

        index = find_input_device(sd, self._device)

        def callback(indata, frames, time_info, status):  # PortAudio thread
            self._audio_out.feed_mic(indata[:, 0].copy())

        self._stream = sd.InputStream(
            samplerate=RATE, channels=1, dtype="int16", device=index, blocksize=960, callback=callback
        )
        self._stream.start()

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()


class WebcamPassthrough:
    def __init__(self, index: int, video_out: VideoOut) -> None:
        self._index = index
        self._video_out = video_out
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cap: Any = None

    def start(self) -> None:
        import cv2  # lazy

        cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"cannot open webcam index {self._index}")
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="webcam", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import cv2

        while not self._stop.is_set():
            ok, bgr = self._cap.read()
            if ok:
                self._video_out.push_webcam_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self._cap.release()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)


class Takeover:
    def __init__(
        self,
        cfg: TakeoverConfig,
        audio_out: AudioOut,
        video_out: VideoOut,
        state: ClientState,
        send: Callable[[dict], bool],
    ) -> None:
        self._cfg = cfg
        self._audio_out = audio_out
        self._video_out = video_out
        self._state = state
        self._send = send
        self._mic: Optional[MicPassthrough] = None
        self._cam: Optional[WebcamPassthrough] = None

    def set(self, on: bool) -> None:
        if on:
            # Local switch first (instant), then tell the server.
            self._audio_out.set_source(SOURCE_MIC)
            self._video_out.set_mode(MODE_TAKEOVER)
            self._state.update(takeover=True)
            self._start_devices()
            self._send(protocol.takeover(True))
        else:
            self._stop_devices()
            self._audio_out.set_source(SOURCE_BOT)
            self._video_out.set_mode(MODE_BOT)
            self._state.update(takeover=False)
            self._send(protocol.takeover(False))

    def toggle(self) -> bool:
        on = not self._state["takeover"]
        self.set(on)
        return on

    def shutdown(self) -> None:
        self._stop_devices()

    def _start_devices(self) -> None:
        errors = []
        if self._cfg.mic_device:
            self._mic = MicPassthrough(self._cfg.mic_device, self._audio_out)
            try:
                self._mic.start()
            except Exception as exc:
                log.exception("takeover microphone failed")
                self._mic = None
                errors.append(f"takeover mic: {exc}")
        if self._cfg.webcam_index is not None:
            self._cam = WebcamPassthrough(self._cfg.webcam_index, self._video_out)
            try:
                self._cam.start()
            except Exception as exc:
                log.exception("takeover webcam failed")
                self._cam = None
                errors.append(f"takeover webcam: {exc}")
        if errors:
            self._state.update(error="; ".join(errors))

    def _stop_devices(self) -> None:
        for dev in (self._mic, self._cam):
            if dev is not None:
                try:
                    dev.stop()
                except Exception:
                    log.exception("stopping takeover device")
        self._mic = self._cam = None
