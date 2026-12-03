import asyncio
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from avatar_service.backend import FakeBackend  # noqa: E402
from avatar_service.server import Settings, create_app  # noqa: E402

SRC_W, SRC_H, SRC_FRAMES = 160, 120, 12  # 0.48 s at 25 fps -> M = 12, N = 24
OUT_W, OUT_H = 192, 108  # different aspect ratio: the video is letterboxed


def make_video(path: Path, fps: int = 25, frames: int = SRC_FRAMES, size=(SRC_W, SRC_H)) -> Path:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((h, w, 3), (60 + 5 * i, 90, 120), np.uint8)
        cv2.circle(img, (w // 2, h // 2), h // 3, (170, 200, 230), -1)  # face
        cv2.circle(img, (w // 2 - 12, h // 2 - 8), 4, (30, 30, 30), -1)
        cv2.circle(img, (w // 2 + 12, h // 2 - 8), 4, (30, 30, 30), -1)
        cv2.ellipse(img, (w // 2, h // 2 + 14), (14, 4), 0, 0, 360, (40, 40, 120), -1)
        writer.write(img)
    writer.release()
    return path


def tone(frames: int, amp: float = 0.5, hz: float = 440.0, offset_frames: int = 0) -> np.ndarray:
    t = (np.arange(frames * 640) + offset_frames * 640) / 16000.0
    return (np.sin(2 * np.pi * hz * t) * amp * 32767).astype("<i2")


@pytest.fixture
def video(tmp_path) -> Path:
    return make_video(tmp_path / "reference.avi")


@pytest.fixture
def settings(tmp_path, video) -> Settings:
    return Settings(backend="fake", reference=str(video), cache_dir=str(tmp_path / "cache"),
                    width=OUT_W, height=OUT_H, max_seconds=10.0)


async def start(settings: Settings, backend=None, wait_ready: bool = True) -> TestClient:
    be = backend if backend is not None else FakeBackend()
    client = TestClient(TestServer(create_app(lambda: be, settings)))
    await client.start_server()
    if wait_ready:
        for _ in range(400):
            r = await client.get("/healthz")
            if (await r.json())["ready"]:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("service did not become ready")
    return client
