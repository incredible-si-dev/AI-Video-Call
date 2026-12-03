"""RemoteAvatar against a stand-in service that follows docs/protocol.md section 4."""
import asyncio
import fractions
import logging

import av
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from standin.audio import TICK_SAMPLES
from standin.engines.remote_avatar import RemoteAvatar

W, H = 64, 48


def jpeg(img: np.ndarray) -> bytes:
    enc = av.CodecContext.create("mjpeg", "w")
    enc.width, enc.height, enc.pix_fmt = img.shape[1], img.shape[0], "yuvj420p"
    enc.time_base = fractions.Fraction(1, 25)
    enc.options = {"qscale": "2"}
    frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuvj420p")
    return b"".join(bytes(p) for p in enc.encode(frame)) + b"".join(bytes(p) for p in enc.encode(None))


def colour(i: int) -> tuple[int, int, int]:
    return (40 + 20 * i, 200 - 15 * i, 100)


class FakeAvatarService:
    def __init__(self, n: int = 6, version: str = "v1"):
        self.ready = True
        self.render_status = 200
        self.bad_length = False
        self.requests: list[tuple[dict, int]] = []
        self.set_reference(n, version)

    def set_reference(self, n: int, version: str) -> None:
        self.n, self.version = n, version
        # Box i moves with i so a wrong index shows up as a wrong position.
        self.boxes = [[4 + i, 8, 20 + i, 24] for i in range(n)]
        self.frames = [np.full((H, W, 3), colour(i), dtype=np.uint8) for i in range(n)]

    async def reference(self, _: web.Request) -> web.Response:
        if not self.ready:
            return web.json_response({"ready": False, "progress": 0.5}, status=503)
        return web.json_response({"version": self.version, "fps": 25, "width": W, "height": H,
                                  "frames": self.n, "boxes": self.boxes})

    async def frame(self, request: web.Request) -> web.Response:
        i = int(request.match_info["i"])
        return web.Response(body=jpeg(self.frames[i]), content_type="image/jpeg")

    async def render(self, request: web.Request) -> web.Response:
        body = await request.read()
        self.requests.append((dict(request.query), len(body)))
        if self.render_status != 200:
            return web.json_response({"error": "busy"}, status=self.render_status)
        k = int(request.query["start_cycle"])
        n = len(body) // 2 // 640
        level = int(np.abs(np.frombuffer(body, dtype="<i2")).max()) if body else 0
        out = bytearray()
        for j in range(n):
            x1, y1, x2, y2 = self.boxes[(k + j) % self.n]
            # Patch value encodes the audio level and frame offset, so tests can check both.
            out += np.full((y2 - y1, x2 - x1, 3), (min(255, level // 128), j, 7), dtype=np.uint8).tobytes()
        if self.bad_length:
            out = out[:-3]
        return web.Response(body=bytes(out), content_type="application/octet-stream",
                            headers={"X-Frames": str(n), "X-Reference-Version": self.version})


@pytest.fixture
async def svc():
    fake = FakeAvatarService()
    app = web.Application()
    app.router.add_get("/v1/reference", fake.reference)
    app.router.add_get("/v1/reference/frames/{i}.jpg", fake.frame)
    app.router.add_post("/v1/render", fake.render)
    server = TestServer(app)
    await server.start_server()
    fake.url = str(server.make_url("")).rstrip("/")
    yield fake
    await server.close()


async def loaded(fake) -> RemoteAvatar:
    a = RemoteAvatar(fake.url, start=False)
    assert await asyncio.to_thread(a.load_reference)
    return a


def speech(ticks: int, level: int = 20000) -> np.ndarray:
    return np.full(ticks * TICK_SAMPLES, level, dtype=np.int16)


def near(a: np.ndarray, rgb) -> bool:
    return bool(np.all(np.abs(a.astype(int) - np.array(rgb)) <= 3))


async def test_placeholder_until_loaded_then_reference_size_and_frames(svc):
    a = RemoteAvatar(svc.url, start=False)
    assert not a.ready and a.idle_frame(0).shape == (720, 1280, 3)
    frames = await a.render(speech(3), 0)
    assert len(frames) == 3 and frames[0].shape == (720, 1280, 3)
    assert svc.requests == []  # nothing sent before the reference is loaded

    assert await asyncio.to_thread(a.load_reference)
    assert a.ready and (a.width, a.height) == (W, H)
    for cycle in (0, 5, 6, 13):  # wraps at N=6
        assert near(a.idle_frame(cycle), colour(cycle % 6))
    await a.aclose()


async def test_render_pastes_patches_into_the_right_boxes_with_wraparound(svc):
    a = await loaded(svc)
    frames = await a.render(speech(4), 4)  # cycles 4,5,0,1
    query, nbytes = svc.requests[0]
    assert query["start_cycle"] == "4" and query["stream"] and nbytes == 4 * 640 * 2
    for j, frame in enumerate(frames):
        idx = (4 + j) % 6
        x1, y1, x2, y2 = svc.boxes[idx]
        assert np.all(frame[y1:y2, x1:x2] == (156, j, 7))  # 20000 // 128 = 156
        outside = frame.copy()
        outside[y1:y2, x1:x2] = colour(idx)
        assert near(outside, colour(idx))
    # The cached reference frame itself is untouched.
    assert near(a.idle_frame(4), colour(4))
    await a.aclose()


async def test_start_cycle_is_sent_modulo_n_and_stream_is_stable(svc):
    a = await loaded(svc)
    await a.render(speech(2), 13)
    await a.render(speech(2), 15)
    (q1, _), (q2, _) = svc.requests
    assert q1["start_cycle"] == "1" and q2["start_cycle"] == "3" and q1["stream"] == q2["stream"]
    await a.aclose()


async def test_long_blocks_are_split_at_50_frames(svc):
    a = await loaded(svc)
    frames = await a.render(speech(120), 0)
    assert len(frames) == 120
    assert [int(q["start_cycle"]) for q, _ in svc.requests] == [0, 50 % 6, 100 % 6]
    assert [n // 1280 for _, n in svc.requests] == [50, 50, 20]
    await a.aclose()


async def test_failures_fall_back_to_idle_frames_and_log_once(svc, caplog):
    a = await loaded(svc)
    svc.render_status = 500
    with caplog.at_level(logging.INFO, logger="standin.avatar"):
        for _ in range(3):
            frames = await a.render(speech(2), 2)
            assert len(frames) == 2 and near(frames[0], colour(2)) and near(frames[1], colour(3))
        svc.render_status = 200
        frames = await a.render(speech(1), 0)
    x1, y1, x2, y2 = svc.boxes[0]
    assert np.all(frames[0][y1:y2, x1:x2] == (156, 0, 7))
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("render failed" in m for m in msgs) == 1 and any("recovered" in m for m in msgs)
    await a.aclose()


async def test_wrong_body_length_is_rejected(svc):
    a = await loaded(svc)
    svc.bad_length = True
    frames = await a.render(speech(2), 0)
    assert near(frames[0], colour(0))
    await a.aclose()


async def test_unreachable_service_does_not_raise():
    a = RemoteAvatar("http://127.0.0.1:1", start=False, timeout_s=0.5)
    with pytest.raises(Exception):
        a.load_reference()
    assert len(await a.render(speech(2), 0)) == 2
    await a.aclose()


async def test_background_loader_waits_for_ready_and_reloads_on_version_change(svc):
    svc.ready = False
    a = RemoteAvatar(svc.url, retry_s=0.05)
    await asyncio.sleep(0.3)
    assert not a.ready
    svc.ready = True
    for _ in range(100):
        if a.ready:
            break
        await asyncio.sleep(0.05)
    assert a.ready and a.version == "v1"

    svc.set_reference(4, "v2")
    frames = await a.render(speech(2), 0)  # mismatch: no lip-sync this time, reload triggered
    assert len(frames) == 2
    for _ in range(100):
        if a.version == "v2":
            break
        await asyncio.sleep(0.05)
    assert a.version == "v2" and near(a.idle_frame(5), colour(1))
    await a.aclose()


async def test_bad_reference_metadata_is_refused(svc):
    svc.boxes[2] = [0, 0, W + 1, 10]
    a = RemoteAvatar(svc.url, start=False)
    with pytest.raises(ValueError, match="outside"):
        await asyncio.to_thread(a.load_reference)
    assert not a.ready
    await a.aclose()


async def test_call_session_shows_lip_synced_patches_while_speaking(harness, svc):
    a = await loaded(svc)
    h = harness(avatar=a)
    await h.session.start()
    seen_patch = seen_idle = False
    for _ in range(4000):  # pump the playout and look at every frame
        h.session.playout.pull_audio()
        frame = h.session.playout.current_frame()
        assert frame.shape == (H, W, 3)
        x1, y1, x2, y2 = svc.boxes[0]
        if frame[10, 10, 2] == 7 or np.any(frame[y1:y2, x1:x2, 2] == 7):
            seen_patch = True
        else:
            seen_idle = True
        if seen_patch and h.session._disclosed and not h.session._active:
            break
        await asyncio.sleep(0)
    assert seen_patch and seen_idle
    assert svc.requests and all(int(q["start_cycle"]) < svc.n for q, _ in svc.requests)
    await a.aclose()
