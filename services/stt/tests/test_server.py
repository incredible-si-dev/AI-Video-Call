import threading
import time

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from stt_service.server import Settings, create_app


class StubBackend:
    def __init__(self):
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.warmed = False
        self.delay = 0.0

    def warmup(self):
        self.warmed = True

    def transcribe(self, audio, language, initial_prompt):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.calls.append((audio.copy(), language, initial_prompt))
        time.sleep(self.delay)
        self.active -= 1
        return "hello world", language


async def client_for(factory, settings=None):
    c = TestClient(TestServer(create_app(factory, settings or Settings(max_audio_s=2.0))))
    await c.start_server()
    return c


async def wait_ready(c, tries=100):
    import asyncio

    for _ in range(tries):
        if (await c.get("/healthz")).status == 200:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never became ready")


def pcm(n=16000, value=1000):
    return np.full(n, value, dtype="<i2").tobytes()


async def test_health_503_while_loading_then_200_and_warmed():
    gate = threading.Event()
    stub = StubBackend()

    def factory():
        gate.wait(5)
        return stub

    c = await client_for(factory)
    try:
        r = await c.get("/healthz")
        assert r.status == 503 and (await r.json())["status"] == "loading"
        assert (await c.post("/transcribe", data=pcm())).status == 503
        gate.set()
        await wait_ready(c)
        assert stub.warmed
    finally:
        await c.close()


async def test_load_failure_reports_503_with_error():
    def factory():
        raise RuntimeError("no gpu")

    c = await client_for(factory)
    try:
        import asyncio

        await asyncio.sleep(0.1)
        r = await c.get("/healthz")
        body = await r.json()
        assert r.status == 503 and body["status"] == "failed" and "no gpu" in body["error"]
    finally:
        await c.close()


async def test_transcribe_converts_pcm_and_passes_options():
    stub = StubBackend()
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)
        r = await c.post("/transcribe", params={"language": "en", "initial_prompt": "Vlad"}, data=pcm(8000, 16384))
        assert r.status == 200
        body = await r.json()
        assert body["text"] == "hello world" and body["language"] == "en"
        assert body["duration_s"] == 0.5 and body["infer_ms"] >= 0
        audio, lang, prompt = stub.calls[0]
        assert audio.dtype == np.float32 and audio.shape == (8000,) and np.allclose(audio, 0.5)
        assert (lang, prompt) == ("en", "Vlad")
    finally:
        await c.close()


async def test_validation():
    stub = StubBackend()
    c = await client_for(lambda: stub, Settings(max_audio_s=1.0, max_prompt_chars=10))
    try:
        await wait_ready(c)
        assert (await c.post("/transcribe", data=b"\x00\x01\x02")).status == 400  # odd length
        assert (await c.post("/transcribe", params={"language": "e n!"}, data=pcm())).status == 400
        assert (await c.post("/transcribe", params={"initial_prompt": "x" * 11}, data=pcm())).status == 400
        assert (await c.post("/transcribe", data=pcm(16000 * 3))).status == 413
        r = await c.post("/transcribe", data=b"")
        assert r.status == 200 and (await r.json())["text"] == ""
        assert stub.calls == []
    finally:
        await c.close()


async def test_gpu_calls_are_serialised():
    import asyncio

    stub = StubBackend()
    stub.delay = 0.05
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)
        rs = await asyncio.gather(*[c.post("/transcribe", data=pcm(1600)) for _ in range(4)])
        assert all(r.status == 200 for r in rs)
        assert len(stub.calls) == 4 and stub.max_active == 1
    finally:
        await c.close()


def test_settings_from_env():
    s = Settings.from_env({"STT_DEVICE": "cpu", "STT_COMPUTE_TYPE": "int8", "PORT": "1234"})
    assert (s.device, s.compute_type, s.port) == ("cpu", "int8", 1234)
    assert s.model_path.endswith("faster-whisper-large-v3-turbo")
