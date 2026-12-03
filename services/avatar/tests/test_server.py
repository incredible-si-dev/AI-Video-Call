import asyncio
import dataclasses
import sys
import threading
import time

import cv2
import numpy as np

from avatar_service.backend import FakeBackend
from conftest import OUT_H, OUT_W, SRC_FRAMES, start, tone

N = 2 * SRC_FRAMES


def area(box) -> int:
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


async def render(client, pcm, start_cycle=0, stream="s"):
    return await client.post("/v1/render", params={"start_cycle": start_cycle, "stream": stream},
                             data=pcm.astype("<i2").tobytes())


def split(body: bytes, boxes) -> list[np.ndarray]:
    out, pos = [], 0
    for x1, y1, x2, y2 in boxes:
        size = (y2 - y1) * (x2 - x1) * 3
        out.append(np.frombuffer(body[pos:pos + size], np.uint8).reshape(y2 - y1, x2 - x1, 3))
        pos += size
    assert pos == len(body)
    return out


class SlowFake(FakeBackend):
    """Fake whose preparation stops half way until released."""

    def __init__(self):
        super().__init__()
        self.at_half = threading.Event()
        self.gate = threading.Event()

    def prepare(self, frames, progress, state_dir):
        progress(0.5)
        self.at_half.set()
        assert self.gate.wait(10)
        return super().prepare(frames, progress, state_dir)


class CountingFake(FakeBackend):
    def __init__(self):
        super().__init__()
        self.active = 0
        self.max_active = 0
        self.calls = []

    def render(self, start_cycle, audio, n_ctx):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.calls.append((start_cycle, len(audio), n_ctx))
        try:
            time.sleep(0.05)
            return super().render(start_cycle, audio, n_ctx)
        finally:
            self.active -= 1


async def test_heavy_libraries_are_not_imported():
    assert "torch" not in sys.modules and "musetalk" not in sys.modules


async def test_not_ready_then_ready_with_progress(settings):
    be = SlowFake()
    client = await start(settings, be, wait_ready=False)
    try:
        r = await client.get("/healthz")
        assert r.status == 200
        assert await r.json() == {"status": "ok", "ready": False, "backend": "fake"}
        assert await asyncio.to_thread(be.at_half.wait, 10)
        for path in ("/v1/reference", "/v1/reference/frames/0.jpg"):
            r = await client.get(path)
            assert r.status == 503
            body = await r.json()
            assert body["ready"] is False and 0.0 < body["progress"] < 1.0
        r = await render(client, tone(5))
        assert r.status == 503
        be.gate.set()
        for _ in range(400):
            if (await (await client.get("/healthz")).json())["ready"]:
                break
            await asyncio.sleep(0.01)
        r = await client.get("/healthz")
        assert await r.json() == {"status": "ok", "ready": True, "backend": "fake"}
        assert (await client.get("/v1/reference")).status == 200
    finally:
        be.gate.set()
        await client.close()


async def test_missing_video_keeps_healthz_up(settings, tmp_path):
    settings = dataclasses.replace(settings, reference=str(tmp_path / "nope.mp4"))
    client = await start(settings, wait_ready=False)
    try:
        await asyncio.sleep(0.1)
        r = await client.get("/healthz")
        body = await r.json()
        assert r.status == 200 and body["ready"] is False and "not found" in body["error"]
        r = await client.get("/v1/reference")
        assert r.status == 503 and (await r.json())["ready"] is False
        assert (await render(client, tone(5))).status == 503
    finally:
        await client.close()


async def test_reference_contract(settings):
    client = await start(settings)
    try:
        r = await client.get("/v1/reference")
        assert r.status == 200
        ref = await r.json()
        assert set(ref) == {"version", "fps", "width", "height", "frames", "boxes"}
        assert ref["fps"] == 25 and (ref["width"], ref["height"]) == (OUT_W, OUT_H)
        assert ref["frames"] == N and len(ref["boxes"]) == N
        for x1, y1, x2, y2 in ref["boxes"]:
            assert 0 <= x1 < x2 <= OUT_W and 0 <= y1 < y2 <= OUT_H
        assert ref["boxes"][3] == ref["boxes"][N - 1 - 3]  # ping-pong
        assert ref["boxes"][0] != ref["boxes"][1]  # per-frame boxes
        assert (await (await client.get("/healthz")).json()) == {"status": "ok", "ready": True, "backend": "fake"}

        r = await client.get("/v1/reference/frames/5.jpg")
        assert r.status == 200 and r.headers["Content-Type"] == "image/jpeg"
        img = cv2.imdecode(np.frombuffer(await r.read(), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (OUT_H, OUT_W, 3)
        a = await (await client.get("/v1/reference/frames/3.jpg")).read()
        b = await (await client.get(f"/v1/reference/frames/{N - 1 - 3}.jpg")).read()
        assert a == b
        assert (await client.get(f"/v1/reference/frames/{N}.jpg")).status == 404
    finally:
        await client.close()


async def test_render_shapes_and_headers(settings):
    client = await start(settings)
    try:
        ref = await (await client.get("/v1/reference")).json()
        r = await render(client, tone(5), start_cycle=2)
        assert r.status == 200
        assert r.headers["Content-Type"] == "application/octet-stream"
        assert r.headers["X-Frames"] == "5"
        assert r.headers["X-Reference-Version"] == ref["version"]
        body = await r.read()
        assert len(body) == 3 * sum(area(b) for b in ref["boxes"][2:7])
        patches = split(body, ref["boxes"][2:7])
        assert all(p.dtype == np.uint8 for p in patches)

        r = await render(client, tone(50), start_cycle=0, stream="max")
        assert r.status == 200 and r.headers["X-Frames"] == "50"
        assert len(await r.read()) == 3 * sum(area(ref["boxes"][c % N]) for c in range(50))
    finally:
        await client.close()


async def test_bad_requests(settings):
    client = await start(settings)
    try:
        pcm = tone(5).astype("<i2").tobytes()

        async def post(params, data):
            return (await client.post("/v1/render", params=params, data=data)).status

        ok = {"start_cycle": 0, "stream": "s"}
        assert await post(ok, pcm) == 200
        assert await post(ok, pcm[:-2]) == 400          # not a multiple of 640 samples
        assert await post(ok, pcm + b"\x00") == 400     # odd byte count
        assert await post(ok, b"") == 400
        assert await post(ok, tone(51).astype("<i2").tobytes()) == 400  # too many frames
        assert await post(ok, tone(500).astype("<i2").tobytes()) == 400
        assert await post({"stream": "s"}, pcm) == 400  # no start_cycle
        assert await post({"start_cycle": "x", "stream": "s"}, pcm) == 400
        assert await post({"start_cycle": -1, "stream": "s"}, pcm) == 400
        assert await post({"start_cycle": 0, "stream": "x" * 65}, pcm) == 400
    finally:
        await client.close()


async def test_wrap_around(settings):
    client = await start(settings)
    try:
        ref = await (await client.get("/v1/reference")).json()
        for k in (N - 2, N + N - 2):  # a start index past N is taken mod N
            r = await render(client, tone(5), start_cycle=k, stream=f"w{k}")
            assert r.status == 200
            expected = [ref["boxes"][(k + j) % N] for j in range(5)]
            patches = split(await r.read(), expected)
            assert [p.shape[:2] for p in patches] == [(b[3] - b[1], b[2] - b[0]) for b in expected]
    finally:
        await client.close()


def mean_patches(body, boxes):
    return [p.astype(np.float32) for p in split(body, boxes)]


async def test_output_depends_on_audio(settings):
    client = await start(settings)
    try:
        ref = await (await client.get("/v1/reference")).json()
        boxes = ref["boxes"][:5]
        quiet = mean_patches(await (await render(client, np.zeros(5 * 640), 0, "a")).read(), boxes)
        soft = mean_patches(await (await render(client, tone(5, 0.02), 0, "b")).read(), boxes)
        loud = mean_patches(await (await render(client, tone(5, 0.5), 0, "c")).read(), boxes)
        for q, s, l in zip(quiet, soft, loud):
            assert not np.array_equal(q, l)
            assert q[:3].mean() < s[:3].mean() < l[:3].mean()  # top rows: brightening scales with the level
        again = mean_patches(await (await render(client, tone(5, 0.5), 0, "d")).read(), boxes)
        assert all(np.array_equal(a, b) for a, b in zip(loud, again))  # deterministic
    finally:
        await client.close()


async def test_left_context_continuation_vs_reset(settings):
    be = CountingFake()
    client = await start(settings, be)
    try:
        ref = await (await client.get("/v1/reference")).json()
        loud, quiet = tone(5, 0.5), np.zeros(5 * 640)

        async def second(stream, k, first_k=0, do_first=True):
            if do_first:
                assert (await render(client, loud, first_k, stream)).status == 200
            r = await render(client, quiet, k, stream)
            return mean_patches(await r.read(), ref["boxes"][k % N:k % N + 5])

        cont = await second("cont", 5)          # K = previous K + 5: continuation
        fresh = await second("fresh", 5, do_first=False)
        assert be.calls[0] == (0, 5 * 640, 0)
        assert be.calls[1] == (5, 10 * 640, 5)  # continuation passes 5 frames of left context
        assert be.calls[2] == (5, 5 * 640, 0)   # a stream never seen starts without context
        assert not np.array_equal(cont[0], fresh[0])        # frame 0 hears the previous (loud) frame
        assert all(np.array_equal(a, b) for a, b in zip(cont[1:], fresh[1:]))  # later frames only hear new audio

        jump = await second("jump", 12, first_k=0)  # not K + 5: reset
        assert be.calls[-1] == (12, 5 * 640, 0)
        base = await second("jump2", 12, do_first=False)
        assert all(np.array_equal(a, b) for a, b in zip(jump, base))

        # streams are independent, and continuation works across the wrap at N
        assert (await render(client, loud, N - 2, "wrap")).status == 200
        assert (await render(client, quiet, (N - 2 + 5) % N, "wrap")).status == 200
        assert be.calls[-1] == ((N - 2 + 5) % N, 10 * 640, 5)
        assert (await render(client, quiet, N - 2, "wrap")).status == 200  # replay of an old index: reset
        assert be.calls[-1] == (N - 2, 5 * 640, 0)
    finally:
        await client.close()


async def test_context_is_capped_at_one_second(settings):
    be = CountingFake()
    client = await start(settings, be)
    try:
        for i in range(3):
            assert (await render(client, tone(20), (i * 20) % N, "cap")).status == 200
        assert be.calls[1][2] == 20 and be.calls[2][2] == 25  # 20 frames, then capped at 25 (= 1 s)
        assert be.calls[2][1] == 45 * 640
    finally:
        await client.close()


async def test_one_gpu_job_at_a_time(settings):
    be = CountingFake()
    client = await start(settings, be)
    try:
        rs = await asyncio.gather(*[render(client, tone(5), 0, f"p{i}") for i in range(4)])
        assert [r.status for r in rs] == [200] * 4
        assert be.max_active == 1
    finally:
        await client.close()


async def test_render_failure_is_500_and_resets_the_stream(settings):
    class Boom(FakeBackend):
        fail = False

        def render(self, start_cycle, audio, n_ctx):
            if self.fail:
                raise RuntimeError("cuda out of memory")
            return super().render(start_cycle, audio, n_ctx)

    be = Boom()
    client = await start(settings, be)
    try:
        be.fail = True
        assert (await render(client, tone(5), 0)).status == 500
        be.fail = False
        assert (await render(client, tone(5), 0)).status == 200
    finally:
        await client.close()
