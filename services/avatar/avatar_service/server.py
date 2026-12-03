"""HTTP layer of the avatar service (contract: docs/protocol.md section 4)."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from aiohttp import web

from .reference import FPS, Reference, AvatarReferenceError, prepare_reference

log = logging.getLogger("avatar")

SAMPLES_PER_FRAME = 640
BYTES_PER_FRAME = SAMPLES_PER_FRAME * 2
MAX_FRAMES = 50
CONTEXT_SAMPLES = 16_000  # up to 1 s of previous audio per stream
MAX_STREAMS = 32
MAX_STREAM_ID = 64


@dataclass
class Settings:
    backend: str = "musetalk"  # "musetalk" | "fake"
    reference: str = "/data/avatar/reference.mp4"
    max_seconds: float = 10.0
    width: int = 1280
    height: int = 720
    cache_dir: str = "/data/avatar/cache"
    jpeg_quality: int = 90
    # MuseTalk only
    models_dir: str = "/models/avatar/musetalk"
    musetalk_dir: str = "/opt/MuseTalk"
    workdir: str = "/tmp/musetalk-work"
    extra_margin: int = 10
    parsing_mode: str = "jaw"
    batch_size: int = 25
    log_level: str = "INFO"
    port: int = 9004

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        d = cls()

        def path(key: str, default: str) -> str:
            return os.path.abspath(e.get(key, default))  # MuseTalk chdirs, so keep every path absolute

        return cls(
            backend=e.get("AVATAR_BACKEND", d.backend),
            reference=path("AVATAR_REFERENCE", d.reference),
            max_seconds=float(e.get("AVATAR_MAX_SECONDS", d.max_seconds)),
            width=int(e.get("AVATAR_WIDTH", d.width)),
            height=int(e.get("AVATAR_HEIGHT", d.height)),
            cache_dir=path("AVATAR_CACHE_DIR", d.cache_dir),
            jpeg_quality=int(e.get("AVATAR_JPEG_QUALITY", d.jpeg_quality)),
            models_dir=path("AVATAR_MODELS_DIR", d.models_dir),
            musetalk_dir=path("AVATAR_MUSETALK_DIR", d.musetalk_dir),
            workdir=path("AVATAR_WORKDIR", d.workdir),
            extra_margin=int(e.get("AVATAR_EXTRA_MARGIN", d.extra_margin)),
            parsing_mode=e.get("AVATAR_PARSING_MODE", d.parsing_mode),
            batch_size=int(e.get("AVATAR_BATCH_SIZE", d.batch_size)),
            log_level=e.get("LOG_LEVEL", d.log_level),
            port=int(e.get("PORT", d.port)),
        )


class _Stream:
    """Left audio context of one stream: where its last render ended (mod N) and its last <= 1 s of audio."""

    def __init__(self, next_cycle: int, audio: np.ndarray) -> None:
        self.next_cycle = next_cycle
        self.audio = audio


class _State:
    def __init__(self) -> None:
        self.backend: Any = None
        self.reference: Reference | None = None
        self.progress = 0.0
        self.error: str | None = None
        self.lock = asyncio.Lock()  # one GPU job at a time
        self.streams: OrderedDict[str, _Stream] = OrderedDict()


_LOAD_TASK = web.AppKey("load_task", asyncio.Task)


def create_app(backend_factory: Callable[[], Any], settings: Settings | None = None) -> web.Application:
    s = settings or Settings()
    app = web.Application()
    state = _State()

    def set_progress(p: float) -> None:
        state.progress = max(0.0, min(1.0, float(p)))

    async def load() -> None:
        t0 = time.perf_counter()
        if not Path(s.reference).is_file():
            state.error = f"reference video not found: {s.reference}"
            log.error("reference video not found: put the owner's video at the path below and restart the "
                      "container; /healthz stays up with ready=false", extra={"fields": {"path": s.reference}})
            return
        try:
            backend = await asyncio.to_thread(backend_factory)
            state.backend = backend
            await asyncio.to_thread(backend.load)
            ref = await asyncio.to_thread(prepare_reference, s, backend, set_progress)
            await asyncio.to_thread(backend.warmup)
            state.reference = ref
            log.info("avatar ready", extra={"fields": {"load_s": round(time.perf_counter() - t0, 2),
                                                       "version": ref.version, "frames": ref.frames}})
        except AvatarReferenceError as exc:
            state.error = str(exc)
            log.error("reference preparation failed", extra={"fields": {"error": str(exc)}})
        except Exception as exc:
            state.error = repr(exc)
            log.exception("avatar load failed")

    async def on_startup(app: web.Application) -> None:
        app[_LOAD_TASK] = asyncio.create_task(load())

    async def on_cleanup(app: web.Application) -> None:
        app[_LOAD_TASK].cancel()

    def not_ready() -> web.Response:
        body: dict[str, Any] = {"ready": False, "progress": round(state.progress, 4)}
        if state.error:
            body["error"] = state.error
        return web.json_response(body, status=503)

    async def healthz(request: web.Request) -> web.Response:
        name = getattr(state.backend, "name", s.backend)
        body: dict[str, Any] = {"status": "ok", "ready": state.reference is not None, "backend": name}
        if state.error:
            body["error"] = state.error
        return web.json_response(body)

    async def reference(request: web.Request) -> web.Response:
        if state.reference is None:
            return not_ready()
        return web.json_response(state.reference.describe())

    async def frame(request: web.Request) -> web.Response:
        ref = state.reference
        if ref is None:
            return not_ready()
        i = int(request.match_info["i"])
        if not 0 <= i < ref.frames:
            return web.json_response({"error": f"frame index must be in [0, {ref.frames})"}, status=404)
        return web.Response(body=ref.jpeg(i), content_type="image/jpeg")

    def bad(msg: str) -> web.Response:
        return web.json_response({"error": msg}, status=400)

    async def render(request: web.Request) -> web.Response:
        ref, backend = state.reference, state.backend
        if ref is None or backend is None:
            return not_ready()
        raw_start = request.query.get("start_cycle")
        try:
            start = int(raw_start) if raw_start is not None else -1
        except ValueError:
            start = -1
        if start < 0:
            return bad("'start_cycle' must be a non-negative integer")
        stream = request.query.get("stream", "default")
        if not stream or len(stream) > MAX_STREAM_ID:
            return bad(f"'stream' must be 1-{MAX_STREAM_ID} characters")
        if request.content_length is not None and request.content_length > MAX_FRAMES * BYTES_PER_FRAME:
            return bad(f"at most {MAX_FRAMES} frames ({MAX_FRAMES * BYTES_PER_FRAME} bytes) per request")
        data = await request.read()
        if not data or len(data) % BYTES_PER_FRAME:
            return bad(f"body must be int16 mono 16 kHz PCM, a non-zero multiple of {SAMPLES_PER_FRAME} samples")
        n = len(data) // BYTES_PER_FRAME
        if n > MAX_FRAMES:
            return bad(f"at most {MAX_FRAMES} frames per request")
        pcm = np.frombuffer(data, dtype="<i2")

        k = start % ref.frames
        async with state.lock:
            prev = state.streams.get(stream)
            ctx = prev.audio if prev is not None and prev.next_cycle == k else pcm[:0]
            audio = np.concatenate([ctx, pcm]) if len(ctx) else pcm
            n_ctx = len(ctx) // SAMPLES_PER_FRAME
            t0 = time.perf_counter()
            try:
                patches = await asyncio.to_thread(backend.render, k, audio, n_ctx)
                if len(patches) != n:
                    raise RuntimeError(f"backend returned {len(patches)} patches for {n} frames")
                for j, p in enumerate(patches):
                    x1, y1, x2, y2 = ref.box((k + j) % ref.frames)
                    if p.dtype != np.uint8 or p.shape != (y2 - y1, x2 - x1, 3):
                        raise RuntimeError(f"patch {j} has shape {p.shape}, box needs {(y2 - y1, x2 - x1, 3)}")
                body = b"".join(np.ascontiguousarray(p).tobytes() for p in patches)
            except Exception:
                state.streams.pop(stream, None)
                log.exception("render failed", extra={"fields": {"stream": stream, "start_cycle": start}})
                return web.json_response({"error": "render failed"}, status=500)
            state.streams[stream] = _Stream((k + n) % ref.frames, audio[-CONTEXT_SAMPLES:].copy())
            state.streams.move_to_end(stream)
            while len(state.streams) > MAX_STREAMS:
                state.streams.popitem(last=False)
            render_ms = (time.perf_counter() - t0) * 1000
        if render_ms > n * 1000 / FPS:
            log.warning("render slower than real time",
                        extra={"fields": {"frames": n, "render_ms": round(render_ms, 1)}})
        else:
            log.debug("rendered", extra={"fields": {"frames": n, "render_ms": round(render_ms, 1),
                                                    "continued": bool(len(ctx))}})
        return web.Response(body=body, content_type="application/octet-stream",
                            headers={"X-Frames": str(n), "X-Reference-Version": ref.version})

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.add_routes([
        web.get("/healthz", healthz),
        web.get("/v1/reference", reference),
        web.get(r"/v1/reference/frames/{i:\d+}.jpg", frame),
        web.post("/v1/render", render),
    ])
    return app
