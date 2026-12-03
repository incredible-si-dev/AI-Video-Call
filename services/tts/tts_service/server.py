"""HTTP layer of the TTS service."""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from aiohttp import web

log = logging.getLogger("tts")

_LOAD_TASK = web.AppKey("load_task", asyncio.Task)
_DONE = object()


@dataclass
class Settings:
    kokoro_dir: str = "/models/tts/kokoro"
    kokoro_voice: str = "af_heart"
    piper_dir: str = "/models/tts/piper"
    piper_voice: str = "en_US-lessac-medium"
    enabled_engines: str = "kokoro,piper"
    default_engine: str = "kokoro"
    device: str = "cuda"
    max_chars: int = 2000
    min_speed: float = 0.5
    max_speed: float = 2.0
    log_level: str = "INFO"
    port: int = 9002

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        d = cls()
        return cls(
            kokoro_dir=e.get("TTS_KOKORO_DIR", d.kokoro_dir),
            kokoro_voice=e.get("TTS_KOKORO_VOICE", d.kokoro_voice),
            piper_dir=e.get("TTS_PIPER_DIR", d.piper_dir),
            piper_voice=e.get("TTS_PIPER_VOICE", d.piper_voice),
            enabled_engines=e.get("TTS_ENGINES", d.enabled_engines),
            default_engine=e.get("TTS_DEFAULT_ENGINE", d.default_engine),
            device=e.get("TTS_DEVICE", d.device),
            max_chars=int(e.get("TTS_MAX_CHARS", d.max_chars)),
            log_level=e.get("LOG_LEVEL", d.log_level),
            port=int(e.get("PORT", d.port)),
        )


class _State:
    def __init__(self) -> None:
        self.backend: Any = None
        self.load_error: str | None = None
        self.lock = asyncio.Lock()  # one synthesis at a time on the GPU


def _client_gone(request: web.Request) -> bool:
    t = request.transport
    return t is None or t.is_closing()


def create_app(backend_factory: Callable[[], Any], settings: Settings | None = None) -> web.Application:
    s = settings or Settings()
    app = web.Application()
    state = _State()

    async def load() -> None:
        t0 = time.perf_counter()
        try:
            backend = await asyncio.to_thread(backend_factory)
            await asyncio.to_thread(backend.warmup)
            state.backend = backend
            log.info("models loaded", extra={"fields": {"load_s": round(time.perf_counter() - t0, 2)}})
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

    async def voices(request: web.Request) -> web.Response:
        if state.backend is None:
            return web.json_response({"error": "model not loaded"}, status=503)
        return web.json_response({"default_engine": state.backend.default_engine,
                                  "engines": state.backend.describe()})

    async def synthesize(request: web.Request) -> web.StreamResponse:
        backend = state.backend
        if backend is None:
            return web.json_response({"error": "model not loaded"}, status=503)
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "body must be JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            return web.json_response({"error": "'text' must be a non-empty string"}, status=400)
        if len(text) > s.max_chars:
            return web.json_response({"error": f"text longer than {s.max_chars} characters"}, status=400)
        for key in ("engine", "voice"):
            if body.get(key) is not None and not isinstance(body[key], str):
                return web.json_response({"error": f"'{key}' must be a string"}, status=400)
        speed = body.get("speed")
        if speed is None:
            speed = 1.0
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not (s.min_speed <= speed <= s.max_speed):
            return web.json_response({"error": f"'speed' must be a number in [{s.min_speed}, {s.max_speed}]"}, status=400)
        try:
            engine, voice = backend.resolve(body.get("engine"), body.get("voice"))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def produce() -> None:
            gen = None
            try:
                gen = backend.stream(engine, voice, float(speed), text)
                for chunk in gen:
                    if stop.is_set():
                        break
                    if chunk:
                        loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                if gen is not None and hasattr(gen, "close"):
                    gen.close()  # runs the generator's cleanup, releasing the model
                loop.call_soon_threadsafe(queue.put_nowait, _DONE)

        resp: web.StreamResponse | None = None
        producer: asyncio.Future | None = None
        t0 = time.perf_counter()
        sent = 0
        aborted = False
        try:
            async with state.lock:
                producer = loop.run_in_executor(None, produce)
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        if _client_gone(request):
                            aborted = True
                            break
                        continue
                    if item is _DONE:
                        break
                    if isinstance(item, Exception):
                        log.error("synthesis failed", extra={"fields": {"error": repr(item)}})
                        if resp is None:
                            return web.json_response({"error": "synthesis failed"}, status=500)
                        break  # mid-stream: ending the stream is all that is left to do
                    if resp is None:
                        resp = web.StreamResponse(headers={
                            "Content-Type": "application/octet-stream",
                            "X-Sample-Rate": str(backend.sample_rate(engine, voice)),
                        })
                        await resp.prepare(request)
                        log.info("first audio", extra={"fields": {
                            "engine": engine, "voice": voice,
                            "first_chunk_ms": round((time.perf_counter() - t0) * 1000, 1)}})
                    try:
                        await resp.write(item)
                    except (ConnectionResetError, ConnectionError):
                        aborted = True
                        break
                    sent += len(item)
                    if _client_gone(request):
                        aborted = True
                        break
        finally:
            stop.set()  # the thread stops after the piece it is generating now
            if producer is not None:
                try:
                    await asyncio.shield(producer)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
        if resp is None:  # nothing was produced and nobody was told yet
            return web.json_response({"error": "no audio produced"}, status=500)
        try:
            await resp.write_eof()
        except (ConnectionResetError, ConnectionError):
            pass
        log.info("synthesized", extra={"fields": {"bytes": sent, "total_ms": round((time.perf_counter() - t0) * 1000, 1),
                                                   "client_disconnected": aborted}})
        return resp

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.add_routes([web.get("/healthz", healthz), web.get("/voices", voices), web.post("/synthesize", synthesize)])
    return app
