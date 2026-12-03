import pytest
from aiohttp import web

from fakeservers import FakeAudioServices, FakeVLLM, _serve


@pytest.fixture
async def vllm_server():
    fake = FakeVLLM()
    server = await _serve([web.post("/v1/chat/completions", fake.handle)])
    fake.url = str(server.make_url("")).rstrip("/")
    yield fake
    await server.close()


@pytest.fixture
async def audio_server():
    fake = FakeAudioServices()
    server = await _serve([web.post("/transcribe", fake.stt), web.post("/synthesize", fake.tts),
                           web.post("/embed", fake.embed)])
    fake.url = str(server.make_url("")).rstrip("/")
    yield fake
    await server.close()
