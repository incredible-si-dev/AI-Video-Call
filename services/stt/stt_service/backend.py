"""The only module that touches faster-whisper. Kept thin; the HTTP layer
(server.py) is tested with this replaced by a stub.

Backend interface used by the server:
    transcribe(audio: float32 ndarray at 16 kHz, language: str, initial_prompt: str | None) -> (text, language)
    warmup() -> None
"""
from __future__ import annotations

import numpy as np


class WhisperBackend:
    def __init__(self, model_path: str, device: str = "cuda", compute_type: str = "float16"):
        from faster_whisper import WhisperModel  # heavy import, only inside the container

        self._model = WhisperModel(model_path, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, language: str, initial_prompt: str | None) -> tuple[str, str]:
        segments, info = self._model.transcribe(
            audio,
            language=language or None,
            beam_size=1,
            vad_filter=False,  # the orchestrator already segmented the speech
            condition_on_previous_text=False,
            initial_prompt=initial_prompt or None,
        )
        # `segments` is a lazy generator: the decoding happens while it is consumed.
        text = " ".join(s.text.strip() for s in segments).strip()
        return text, info.language

    def warmup(self) -> None:
        rng = np.random.default_rng(0)
        self.transcribe((rng.standard_normal(16_000) * 0.01).astype(np.float32), "en", None)
