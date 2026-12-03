"""HTTP layer of the STT service."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from aiohttp import web

log = logging.getLogger("stt")

SAMPLE_RATE = 16_000
_LOAD_TASK = web.AppKey("load_task", asyncio.Task)


@dataclass
class Settings:
    model_path: str = "/models/stt/faster-whisper-large-v3-turbo"
    device: str = "cuda"  # cuda | cpu
    compute_type: str = "float16"  # float16 | int8_float16 | int8
    max_audio_s: float = 120.0
    max_prompt_chars: int = 500
    log_level: str = "INFO"
    port: int = 9001

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        d = cls()
        return cls(
            model_path=e.get("STT_MODEL_PATH", d.model_path),
            device=e.get("STT_DEVICE", d.device),
            compute_type=e.get("STT_COMPUTE_TYPE", d.compute_type),
            max_audio_s=float(e.get("STT_MAX_AUDIO_S", d.max_audio_s)),
            max_prompt_chars=int(e.get("STT_MAX_PROMPT_CHARS", d.max_prompt_chars)),
            log_level=e.get("LOG_LEVEL", d.log_level),
            port=int(e.get("PORT", d.port)),
        )


class _State:
    def __init__(self) -> None:
        self.backend: Any = None
        self.load_error: str | None = None
        self.gpu_lock = asyncio.Lock()  # one decode at a time on the GPU


def create_app(backend_factory: Callable[[], Any], settings: Settings | None = None) -> web.Application:
    """``backend_factory`` loads the model; it runs in a worker thread at start-up
    so /healthz can answer 503 while it loads."""
    s = settings or Settings()
    app = web.Application(client_max_size=int(s.max_audio_s * SAMPLE_RATE * 2) + 1024)

    state = _State()

    async def load() -> None:
        t0 = time.perf_counter()
        try:
            backend = await asyncio.to_thread(backend_factory)
            await asyncio.to_thread(backend.warmup)
            state.backend = backend
            log.info("model loaded", extra={"fields": {"load_s": round(time.perf_counter() - t0, 2)}})
        except Exception as exc:  # stay up and report 503 rather than crash-loop silently
            state.load_error = repr(exc)
            log.exception("model load failed")

    async def on_startup(app: web.Application) -> None:
        app[_LOAD_TASK] = asyncio.create_task(load())

    async def on_cleanup(app: web.Application) -> None:
        app[_LOAD_TASK].cancel()

    async def healthz(request: web.Request) -> web.Response:
        if state.backend is not None:
            return web.json_response({"status": "ok"})
        err = state.load_error
        return web.json_response({"status": "failed" if err else "loading", "error": err}, status=503)

    async def transcribe(request: web.Request) -> web.Response:
        backend = state.backend
        if backend is None:
            return web.json_response({"error": "model not loaded"}, status=503)
        language = request.query.get("language", "en")
        if not language.isalpha() or len(language) > 8:
            return web.json_response({"error": "invalid language"}, status=400)
        prompt = request.query.get("initial_prompt") or None
        if prompt and len(prompt) > s.max_prompt_chars:
            return web.json_response({"error": f"initial_prompt longer than {s.max_prompt_chars} chars"}, status=400)
        try:
            raw = await request.read()
        except web.HTTPRequestEntityTooLarge:
            return web.json_response({"error": f"audio longer than {s.max_audio_s:g} s"}, status=413)
        if len(raw) % 2:
            return web.json_response({"error": "body must be int16 PCM (even number of bytes)"}, status=400)
        pcm = np.frombuffer(raw, dtype="<i2")
        duration = len(pcm) / SAMPLE_RATE
        if duration > s.max_audio_s:
            return web.json_response({"error": f"audio longer than {s.max_audio_s:g} s"}, status=413)
        if len(pcm) == 0:
            return web.json_response({"text": "", "language": language, "duration_s": 0.0, "infer_ms": 0.0})
        audio = pcm.astype(np.float32) / 32768.0
        async with state.gpu_lock:
            t0 = time.perf_counter()
            text, lang = await asyncio.to_thread(backend.transcribe, audio, language, prompt)
            infer_ms = (time.perf_counter() - t0) * 1000
        log.info("transcribed", extra={"fields": {"duration_s": round(duration, 2), "infer_ms": round(infer_ms, 1),
                                                   "chars": len(text)}})
        return web.json_response({"text": text, "language": lang, "duration_s": round(duration, 3),
                                  "infer_ms": round(infer_ms, 1)})

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.add_routes([web.get("/healthz", healthz), web.post("/transcribe", transcribe)])
    return app
