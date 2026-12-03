"""Model-specific code: Kokoro and Piper behind one small interface.

Targets
- ``kokoro`` 0.9.4 (hexgrad, Apache-2.0): ``KModel(repo_id, config=..., model=...)`` and
  ``KPipeline(lang_code, repo_id, model=<KModel>)``; calling a pipeline yields results with
  ``.audio`` (float32 tensor at 24 kHz). Voices are ``voices/<name>.pt`` files, loaded from disk.
- ``piper-tts`` 1.x from OHF-Voice/piper1-gpl (the maintained fork, GPL-3.0-or-later; it
  replaced the archived MIT original ``rhasspy/piper``): ``PiperVoice.load(path, use_cuda=...)``,
  ``voice.synthesize(text, syn_config=SynthesisConfig(length_scale=...))`` yields one
  ``AudioChunk`` per sentence with ``audio_int16_bytes`` and ``sample_rate``. The service runs in
  its own container and is reached only over HTTP, which is how the GPL obligation is kept
  contained; the orchestrator never imports it.

Backend interface used by the server (the server tests replace the whole object):
    default_engine: str
    describe() -> {engine: {"sample_rate", "default_voice", "voices": [...]}}
    resolve(engine | None, voice | None) -> (engine, voice)        raises ValueError if unknown
    sample_rate(engine, voice) -> int
    stream(engine, voice, speed, text) -> Iterator[bytes]           blocking; int16 mono PCM
    warmup() -> None
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .splitter import split_text

KOKORO_RATE = 24_000


def float_to_pcm16(audio: Any) -> bytes:
    """float audio in [-1, 1] (numpy array or CPU/GPU torch tensor) -> little-endian int16 bytes."""
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    return np.clip(a * 32767.0, -32768, 32767).astype("<i2").tobytes()


class KokoroBackend:
    def __init__(self, model_dir: str, device: str = "cuda", default_voice: str = "af_heart"):
        import torch  # heavy imports, only inside the container
        from kokoro import KModel

        self._dir = Path(model_dir)
        self._device = device
        self._torch = torch
        self._model = KModel(
            repo_id="hexgrad/Kokoro-82M",
            config=str(self._dir / "config.json"),
            model=str(self._dir / "kokoro-v1_0.pth"),
        ).to(device).eval()
        self._pipelines: dict[str, Any] = {}
        self.default_voice = default_voice

    def voices(self) -> list[str]:
        return sorted(p.stem for p in (self._dir / "voices").glob("*.pt"))

    def _pipeline(self, voice: str) -> Any:
        from kokoro import KPipeline

        lang = voice[0]  # 'a' American, 'b' British: the first letter of the voice name
        if lang not in self._pipelines:
            self._pipelines[lang] = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M", model=self._model)
        return self._pipelines[lang]

    def stream(self, voice: str, speed: float, text: str) -> Iterator[bytes]:
        pipe = self._pipeline(voice)
        voice_file = str(self._dir / "voices" / f"{voice}.pt")
        with self._torch.inference_mode():
            for piece in split_text(text):  # short first piece = quick first audio
                for result in pipe(piece, voice=voice_file, speed=speed, split_pattern=None):
                    if result.audio is not None:
                        yield float_to_pcm16(result.audio)


class PiperBackend:
    def __init__(self, model_root: str, default_voice: str = "en_US-lessac-medium", use_cuda: bool = False):
        self._root = Path(model_root)
        self._use_cuda = use_cuda
        self._files = {p.stem: p for p in self._root.rglob("*.onnx")}  # stem is e.g. en_US-lessac-medium
        self._loaded: dict[str, Any] = {}
        self.default_voice = default_voice

    def voices(self) -> list[str]:
        return sorted(self._files)

    def _voice(self, name: str) -> Any:
        if name not in self._loaded:
            from piper import PiperVoice

            self._loaded[name] = PiperVoice.load(self._files[name], use_cuda=self._use_cuda)
        return self._loaded[name]

    def sample_rate(self, voice: str) -> int:
        return int(self._voice(voice).config.sample_rate)

    def stream(self, voice: str, speed: float, text: str) -> Iterator[bytes]:
        from piper import SynthesisConfig

        cfg = SynthesisConfig(length_scale=1.0 / speed)  # length_scale < 1 is faster
        for chunk in self._voice(voice).synthesize(text, syn_config=cfg):
            yield chunk.audio_int16_bytes


class TTSBackend:
    """Routes a request to Kokoro or Piper. Either engine may be absent."""

    def __init__(self, kokoro: KokoroBackend | None, piper: PiperBackend | None, default_engine: str = "kokoro"):
        self._engines: dict[str, Any] = {k: v for k, v in (("kokoro", kokoro), ("piper", piper)) if v is not None}
        if default_engine not in self._engines:
            raise ValueError(f"default engine {default_engine!r} is not enabled (enabled: {sorted(self._engines)})")
        self.default_engine = default_engine

    def describe(self) -> dict[str, dict]:
        out = {}
        for name, b in self._engines.items():
            out[name] = {
                "sample_rate": KOKORO_RATE if name == "kokoro" else b.sample_rate(b.default_voice),
                "default_voice": b.default_voice,
                "voices": b.voices(),
            }
        return out

    def resolve(self, engine: str | None, voice: str | None) -> tuple[str, str]:
        engine = engine or self.default_engine
        if engine not in self._engines:
            raise ValueError(f"unknown engine {engine!r}; available: {sorted(self._engines)}")
        b = self._engines[engine]
        voice = voice or b.default_voice
        if voice not in b.voices():
            raise ValueError(f"unknown voice {voice!r} for engine {engine!r}")
        return engine, voice

    def sample_rate(self, engine: str, voice: str) -> int:
        return KOKORO_RATE if engine == "kokoro" else self._engines[engine].sample_rate(voice)

    def stream(self, engine: str, voice: str, speed: float, text: str) -> Iterator[bytes]:
        return self._engines[engine].stream(voice, speed, text)

    def warmup(self) -> None:
        for name, b in self._engines.items():
            for _ in b.stream(b.default_voice, 1.0, "Warming up."):
                pass
