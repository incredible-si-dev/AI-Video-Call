"""Voice activity detection with Silero VAD (v5 ONNX), in process on the CPU."""
from __future__ import annotations

from typing import Any

import numpy as np

_SR = 16_000
_WINDOW = 512
_CONTEXT = 64  # v5 expects the last 64 samples of the previous window in front of each window


class SileroVAD:
    window_samples = _WINDOW

    def __init__(self, model_path: str = "/models/vad/silero/silero_vad.onnx", session: Any = None):
        if session is None:
            import onnxruntime as ort  # lazy: the module imports without it

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            session = ort.InferenceSession(str(model_path), sess_options=opts,
                                           providers=["CPUExecutionProvider"])
        self._session = session
        self._sr = np.array(_SR, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT, dtype=np.float32)

    def speech_prob(self, window: np.ndarray) -> float:
        w = np.asarray(window)
        if w.dtype == np.int16:
            w = w.astype(np.float32) / 32768.0
        else:
            w = w.astype(np.float32, copy=False)
        if w.shape != (_WINDOW,):
            raise ValueError(f"expected a window of {_WINDOW} samples, got shape {w.shape}")
        x = np.concatenate([self._context, w])[None, :]
        out, state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._state = np.asarray(state, dtype=np.float32)
        self._context = x[0, -_CONTEXT:].copy()
        return float(np.asarray(out).reshape(-1)[0])
