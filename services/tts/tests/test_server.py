import asyncio
import threading
import time

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from tts_service.server import Settings, create_app


class StubBackend:
    default_engine = "kokoro"

    def __init__(self, chunks=5, delay=0.0, fail_at=None):
        self.n_chunks = chunks
        self.delay = delay
        self.fail_at = fail_at
        self.produced = 0
        self.closed = threading.Event()
        self.requests = []
        self.warmed = False
        self.active = 0
        self.max_active = 0

    def warmup(self):
        self.warmed = True

    def describe(self):
        return {"kokoro": {"sample_rate": 24000, "default_voice": "af_heart", "voices": ["af_heart", "bf_emma"]},
                "piper": {"sample_rate": 22050, "default_voice": "p1", "voices": ["p1"]}}

    def resolve(self, engine, voice):
        engine = engine or "kokoro"
        if engine not in ("kokoro", "piper"):
            raise ValueError(f"unknown engine {engine!r}")
        voice = voice or ("af_heart" if engine == "kokoro" else "p1")
        if voice not in ("af_heart", "bf_emma", "p1"):
            raise ValueError(f"unknown voice {voice!r}")
        return engine, voice

    def sample_rate(self, engine, voice):
        return 24000 if engine == "kokoro" else 22050

    def stream(self, engine, voice, speed, text):
        self.requests.append((engine, voice, speed, text))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            for i in range(self.n_chunks):
                if self.fail_at == i:
                    raise RuntimeError("model blew up")
                time.sleep(self.delay)
                self.produced += 1
                yield np.full(480, i + 1, dtype="<i2").tobytes()
        finally:
            self.active -= 1
            self.closed.set()


async def client_for(factory, **kw):
    c = TestClient(TestServer(create_app(factory, Settings(**kw))))
    await c.start_server()
    return c


async def wait_ready(c):
    for _ in range(100):
        if (await c.get("/healthz")).status == 200:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never became ready")


async def test_health_503_then_200_and_voices():
    gate = threading.Event()
    stub = StubBackend()

    def factory():
        gate.wait(5)
        return stub

    c = await client_for(factory)
    try:
        r = await c.get("/healthz")
        assert r.status == 503 and (await r.json())["status"] == "loading"
        assert (await c.post("/synthesize", json={"text": "hi"})).status == 503
        assert (await c.get("/voices")).status == 503
        gate.set()
        await wait_ready(c)
        assert stub.warmed
        body = await (await c.get("/voices")).json()
        assert body["default_engine"] == "kokoro"
        assert body["engines"]["piper"]["sample_rate"] == 22050
    finally:
        await c.close()


async def test_load_failure_reported():
    def factory():
        raise RuntimeError("no weights")

    c = await client_for(factory)
    try:
        await asyncio.sleep(0.1)
        r = await c.get("/healthz")
        assert r.status == 503 and "no weights" in (await r.json())["error"]
    finally:
        await c.close()


async def test_streams_pcm_with_sample_rate_header_and_defaults():
    stub = StubBackend(chunks=4)
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)
        r = await c.post("/synthesize", json={"text": "Hello there."})
        assert r.status == 200 and r.headers["X-Sample-Rate"] == "24000"
        assert r.headers.get("Transfer-Encoding") == "chunked"
        data = await r.read()
        pcm = np.frombuffer(data, dtype="<i2")
        assert len(pcm) == 4 * 480 and pcm[0] == 1 and pcm[-1] == 4
        assert stub.requests[0] == ("kokoro", "af_heart", 1.0, "Hello there.")
        r = await c.post("/synthesize", json={"text": "x", "engine": "piper", "speed": 1.25})
        assert r.headers["X-Sample-Rate"] == "22050"
        await r.read()
        assert stub.requests[1] == ("piper", "p1", 1.25, "x")
    finally:
        await c.close()


async def test_first_chunk_arrives_before_generation_finishes():
    stub = StubBackend(chunks=10, delay=0.1)
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)
        t0 = time.perf_counter()
        r = await c.post("/synthesize", json={"text": "long text"})
        first = await r.content.readany()
        assert first and time.perf_counter() - t0 < 0.7  # the whole thing would take 1 s
        assert stub.produced < 10
        r.close()
    finally:
        await c.close()


async def test_validation():
    stub = StubBackend()
    c = await client_for(lambda: stub, max_chars=20)
    try:
        await wait_ready(c)
        bad = [
            {"text": ""}, {"text": "   "}, {"text": 5}, {}, {"text": "x" * 21},
            {"text": "a", "speed": 5}, {"text": "a", "speed": 0.1}, {"text": "a", "speed": "fast"},
            {"text": "a", "engine": "festival"}, {"text": "a", "voice": "nobody"}, {"text": "a", "engine": 3},
        ]
        for body in bad:
            r = await c.post("/synthesize", json=body)
            assert r.status == 400, body
        assert (await c.post("/synthesize", data=b"nope")).status == 400
        assert (await c.post("/synthesize", json=["a"])).status == 400
        assert stub.requests == []
    finally:
        await c.close()


async def test_client_disconnect_stops_generation():
    stub = StubBackend(chunks=400, delay=0.02)  # 8 s if left alone
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)
        r = await c.post("/synthesize", json={"text": "a long reply"})
        await r.content.readany()
        r.close()  # the orchestrator cancelling a reply
        assert await asyncio.to_thread(stub.closed.wait, 2.0), "generator was not closed"
        produced = stub.produced
        await asyncio.sleep(0.2)
        assert stub.produced == produced and produced < 100
        # and the service is free again for the next request
        stub.n_chunks = 2
        r2 = await asyncio.wait_for(c.post("/synthesize", json={"text": "next"}), 2)
        assert len(await r2.read()) == 2 * 480 * 2
    finally:
        await c.close()


async def test_error_before_audio_is_500_and_midstream_error_ends_stream():
    stub = StubBackend(fail_at=0)
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)
        assert (await c.post("/synthesize", json={"text": "a"})).status == 500
        stub.fail_at = 2
        r = await c.post("/synthesize", json={"text": "a"})
        assert r.status == 200
        try:
            data = await r.read()
        except Exception:
            data = b""
        assert len(data) <= 2 * 480 * 2
    finally:
        await c.close()


async def test_requests_are_serialised():
    stub = StubBackend(chunks=3, delay=0.02)
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)

        async def one():
            r = await c.post("/synthesize", json={"text": "a"})
            return len(await r.read())

        sizes = await asyncio.gather(*[one() for _ in range(3)])
        assert sizes == [3 * 480 * 2] * 3 and stub.max_active == 1
    finally:
        await c.close()


def test_settings_from_env():
    s = Settings.from_env({"TTS_KOKORO_VOICE": "bf_emma", "TTS_ENGINES": "piper", "TTS_DEFAULT_ENGINE": "piper"})
    assert (s.kokoro_voice, s.enabled_engines, s.default_engine) == ("bf_emma", "piper", "piper")
