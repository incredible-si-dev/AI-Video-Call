import asyncio

import numpy as np
import pytest

from standin.engines.remote import RemoteEmbedder, RemoteSTT, RemoteTTS


async def test_stt_happy_path_sends_raw_pcm(audio_server):
    stt = RemoteSTT(audio_server.url, initial_prompt="Vlad, Kubernetes")
    pcm = (np.arange(1600) % 100).astype(np.int16)
    assert await stt.transcribe(pcm, "en") == "hello there"
    query, body = audio_server.stt_requests[0]
    assert query == {"language": "en", "initial_prompt": "Vlad, Kubernetes"}
    assert np.array_equal(np.frombuffer(body, dtype="<i2"), pcm)
    await stt.aclose()


async def test_stt_error_status_raises(audio_server):
    audio_server.stt_status = 503
    stt = RemoteSTT(audio_server.url)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        await stt.transcribe(np.zeros(160, dtype=np.int16), "en")
    await stt.aclose()


async def test_stt_unreachable_raises():
    stt = RemoteSTT("http://127.0.0.1:1", timeout_s=1)
    with pytest.raises(Exception):
        await stt.transcribe(np.zeros(160, dtype=np.int16), "en")
    await stt.aclose()


async def test_tts_odd_chunks_and_sample_rate_header(audio_server):
    audio_server.tts_chunks = [b"\x01\x00\x02", b"\x00\x03\x00\x04", b"\x00"]  # 3, 4, 1 bytes
    audio_server.tts_rate = "22050"
    tts = RemoteTTS(audio_server.url, engine="piper", voice="lessac", speed=1.1)
    assert tts.sample_rate == 22050
    rate_at_first_chunk = None
    chunks = []
    async for c in tts.synthesize("Hello."):
        if rate_at_first_chunk is None:
            rate_at_first_chunk = tts.sample_rate
        chunks.append(c)
    assert rate_at_first_chunk == 22050
    assert all(c.dtype == np.int16 for c in chunks)
    assert np.concatenate(chunks).tolist() == [1, 2, 3, 4]
    assert audio_server.tts_requests[0] == {"text": "Hello.", "engine": "piper", "voice": "lessac", "speed": 1.1}
    await tts.aclose()


async def test_tts_rate_taken_from_header_not_default(audio_server):
    audio_server.tts_rate = "16000"
    audio_server.tts_chunks = [b"\x01\x00"]
    tts = RemoteTTS(audio_server.url)  # kokoro default 24000
    assert tts.sample_rate == 24000
    async for _ in tts.synthesize("x"):
        break
    assert tts.sample_rate == 16000
    await tts.aclose()


async def test_tts_missing_header_and_http_errors(audio_server):
    audio_server.tts_rate = ""
    tts = RemoteTTS(audio_server.url)
    with pytest.raises(RuntimeError, match="X-Sample-Rate"):
        async for _ in tts.synthesize("x"):
            pass
    audio_server.tts_status = 500
    with pytest.raises(RuntimeError, match="HTTP 500"):
        async for _ in tts.synthesize("x"):
            pass
    await tts.aclose()


async def test_embedder_happy_path_batches(audio_server):
    # The embedder is synchronous; run it off the loop that serves the fake.
    emb = RemoteEmbedder(audio_server.url, batch_size=2)
    out = await asyncio.to_thread(emb.embed, ["a", "b", "c"])
    assert out.shape == (3, 1024) and out.dtype == np.float32
    assert emb.id == "bge-m3" and emb.dim == 1024
    assert audio_server.embed_batches == [["a", "b"], ["c"]]
    empty = await asyncio.to_thread(emb.embed, [])
    assert empty.shape == (0, 1024)
    emb.close()


async def test_embedder_errors(audio_server):
    emb = RemoteEmbedder(audio_server.url, batch_size=2)
    audio_server.embed_status = 500
    with pytest.raises(RuntimeError, match="HTTP 500"):
        await asyncio.to_thread(emb.embed, ["a"])
    audio_server.embed_status = 200
    audio_server.embed_id = "other-model"
    with pytest.raises(RuntimeError, match="other-model"):
        await asyncio.to_thread(emb.embed, ["a"])
    emb.close()
