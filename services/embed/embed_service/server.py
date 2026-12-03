"""HTTP layer of the embedding service."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from aiohttp import web

log = logging.getLogger("embed")

MODEL_ID = "bge-m3"
DIM = 1024
_LOAD_TASK = web.AppKey("load_task", asyncio.Task)


@dataclass
class Settings:
    model_path: str = "/models/embed/bge-m3"
    device: str = "cuda"
    fp16: bool = True
    batch_size: int = 32  # texts per model call
    max_texts: int = 256  # per request
    max_chars: int = 20_000  # per text; the model itself truncates to max_seq_length tokens
    max_seq_length: int = 512
    log_level: str = "INFO"
    port: int = 9003

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        d = cls()
        return cls(
            model_path=e.get("EMBED_MODEL_PATH", d.model_path),
            device=e.get("EMBED_DEVICE", d.device),
            fp16=e.get("EMBED_FP16", "1").lower() not in ("0", "false", "no"),
            batch_size=int(e.get("EMBED_BATCH_SIZE", d.batch_size)),
            max_texts=int(e.get("EMBED_MAX_TEXTS", d.max_texts)),
            max_chars=int(e.get("EMBED_MAX_CHARS", d.max_chars)),
            max_seq_length=int(e.get("EMBED_MAX_SEQ_LENGTH", d.max_seq_length)),
            log_level=e.get("LOG_LEVEL", d.log_level),
            port=int(e.get("PORT", d.port)),
        )


class _State:
    def __init__(self) -> None:
        self.backend: Any = None
        self.load_error: str | None = None
        self.lock = asyncio.Lock()


def create_app(backend_factory: Callable[[], Any], settings: Settings | None = None) -> web.Application:
    s = settings or Settings()
    app = web.Application(client_max_size=s.max_texts * s.max_chars * 4 + 4096)
    state = _State()

    async def load() -> None:
        t0 = time.perf_counter()
        try:
            backend = await asyncio.to_thread(backend_factory)
            await asyncio.to_thread(backend.warmup)
            state.backend = backend
            log.info("model loaded", extra={"fields": {"load_s": round(time.perf_counter() - t0, 2)}})
        except Exception as exc:
            state.load_error = repr(exc)
            log.exception("model load failed")

    async def on_startup(app: web.Application) -> None:
        app[_LOAD_TASK] = asyncio.create_task(load())

    async def on_cleanup(app: web.Application) -> None:
        app[_LOAD_TASK].cancel()

    async def healthz(request: web.Request) -> web.Response:
        if state.backend is not None:
            return web.json_response({"status": "ok"})
        return web.json_response({"status": "failed" if state.load_error else "loading", "error": state.load_error},
                                 status=503)

    async def embed(request: web.Request) -> web.Response:
        if state.backend is None:
            return web.json_response({"error": "model not loaded"}, status=503)
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "body must be JSON"}, status=400)
        texts = body.get("texts") if isinstance(body, dict) else None
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            return web.json_response({"error": "'texts' must be a list of strings"}, status=400)
        if len(texts) > s.max_texts:
            return web.json_response({"error": f"at most {s.max_texts} texts per request"}, status=400)
        too_long = next((i for i, t in enumerate(texts) if len(t) > s.max_chars), None)
        if too_long is not None:
            return web.json_response({"error": f"texts[{too_long}] is longer than {s.max_chars} characters"}, status=400)
        t0 = time.perf_counter()
        parts: list[np.ndarray] = []
        for i in range(0, len(texts), s.batch_size):
            async with state.lock:  # released between batches so a big request cannot starve others
                parts.append(await asyncio.to_thread(state.backend.embed, texts[i:i + s.batch_size]))
        vecs = np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, DIM), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.where(norms > 0, norms, 1.0)
        log.info("embedded", extra={"fields": {"texts": len(texts), "ms": round((time.perf_counter() - t0) * 1000, 1)}})
        return web.json_response({"id": MODEL_ID, "dim": int(vecs.shape[1]) if len(vecs) else DIM,
                                  "vectors": vecs.tolist()})

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.add_routes([web.get("/healthz", healthz), web.post("/embed", embed)])
    return app
