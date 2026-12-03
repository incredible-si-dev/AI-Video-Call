import asyncio
import threading

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from embed_service.server import DIM, Settings, create_app


class StubBackend:
    """Unnormalised vectors whose first component encodes the text length."""

    def __init__(self):
        self.batches: list[list[str]] = []
        self.warmed = False
        self.active = 0
        self.max_active = 0

    def warmup(self):
        self.warmed = True

    def embed(self, texts):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.batches.append(list(texts))
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, 0] = 3.0 * (len(t) + 1)
            out[i, 1] = 4.0 * (len(t) + 1)
        self.active -= 1
        return out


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


async def test_health_503_before_load_then_200():
    gate = threading.Event()
    stub = StubBackend()

    def factory():
        gate.wait(5)
        return stub

    c = await client_for(factory)
    try:
        r = await c.get("/healthz")
        assert r.status == 503 and (await r.json())["status"] == "loading"
        assert (await c.post("/embed", json={"texts": ["a"]})).status == 503
        gate.set()
        await wait_ready(c)
        assert stub.warmed
    finally:
        await c.close()


async def test_load_failure_is_reported():
    def factory():
        raise RuntimeError("weights missing")

    c = await client_for(factory)
    try:
        await asyncio.sleep(0.1)
        r = await c.get("/healthz")
        assert r.status == 503 and "weights missing" in (await r.json())["error"]
    finally:
        await c.close()


async def test_embed_shape_id_dim_and_l2_normalised():
    stub = StubBackend()
    c = await client_for(lambda: stub)
    try:
        await wait_ready(c)
        r = await c.post("/embed", json={"texts": ["a", "bbb"]})
        assert r.status == 200
        body = await r.json()
        assert body["id"] == "bge-m3" and body["dim"] == 1024
        v = np.array(body["vectors"])
        assert v.shape == (2, 1024)
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        assert np.allclose(v[0, :2], [0.6, 0.8], atol=1e-5)
    finally:
        await c.close()


async def test_batches_internally_and_keeps_order():
    stub = StubBackend()
    c = await client_for(lambda: stub, batch_size=3)
    try:
        await wait_ready(c)
        texts = [str(i) * (i + 1) for i in range(7)]
        r = await c.post("/embed", json={"texts": texts})
        assert r.status == 200
        assert [len(b) for b in stub.batches[-3:]] == [3, 3, 1]
        assert [t for b in stub.batches[-3:] for t in b] == texts
        assert len((await r.json())["vectors"]) == 7
    finally:
        await c.close()


async def test_validation_caps():
    stub = StubBackend()
    c = await client_for(lambda: stub, max_texts=3, max_chars=10)
    try:
        await wait_ready(c)
        n = len(stub.batches)
        assert (await c.post("/embed", json={"texts": ["a"] * 4})).status == 400
        assert (await c.post("/embed", json={"texts": ["x" * 11]})).status == 400
        assert (await c.post("/embed", json={"texts": "nope"})).status == 400
        assert (await c.post("/embed", json={"texts": [1, 2]})).status == 400
        assert (await c.post("/embed", json=["a"])).status == 400
        assert (await c.post("/embed", data=b"not json")).status == 400
        assert len(stub.batches) == n  # nothing reached the model
        r = await c.post("/embed", json={"texts": []})
        assert r.status == 200 and (await r.json())["vectors"] == []
    finally:
        await c.close()


async def test_concurrent_requests_do_not_overlap_on_the_model():
    stub = StubBackend()
    c = await client_for(lambda: stub, batch_size=2)
    try:
        await wait_ready(c)
        rs = await asyncio.gather(*[c.post("/embed", json={"texts": ["a", "b", "c", "d"]}) for _ in range(4)])
        assert all(r.status == 200 for r in rs)
        assert stub.max_active == 1
    finally:
        await c.close()
