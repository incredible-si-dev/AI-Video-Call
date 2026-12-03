"""Client for the MuseTalk avatar container (contract: docs/protocol.md section 4).

The orchestrator keeps the looped reference video itself, JPEG-compressed, because
``idle_frame`` is called on every 40 ms tick and must never wait on the network.
``render`` sends 16 kHz audio and gets back only the lip-synced face patch of each
frame, which is pasted onto the matching reference frame.

Failures never stall the call. Until the reference has loaded, and whenever a
render fails, the frames come back without lip-sync (the idle loop, or a
neutral placeholder before the first load), and the audio carries on.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import av
import httpx
import numpy as np

from ..audio import TICK_SAMPLES, downsample_48k_to_16k
from .base import Frame

log = logging.getLogger("standin.avatar")

SAMPLES_16K_PER_FRAME = 640
MAX_FRAMES_PER_REQUEST = 50


class _JpegDecoder:
    """One PyAV MJPEG decoder per thread (codec contexts are not thread-safe)."""

    def __init__(self) -> None:
        self._local = threading.local()

    def decode(self, data: bytes) -> np.ndarray:
        ctx = getattr(self._local, "ctx", None)
        if ctx is None:
            ctx = self._local.ctx = av.CodecContext.create("mjpeg", "r")
        frames = ctx.decode(av.Packet(data))
        if not frames:
            raise ValueError("JPEG did not decode to a frame")
        return frames[0].to_ndarray(format="rgb24")


@dataclass
class _Reference:
    version: str
    width: int
    height: int
    jpegs: list[bytes]
    boxes: list[tuple[int, int, int, int]]

    @property
    def frames(self) -> int:
        return len(self.jpegs)

    def patch_bytes(self, start_cycle: int, n: int) -> int:
        total = 0
        for j in range(n):
            x1, y1, x2, y2 = self.boxes[(start_cycle + j) % self.frames]
            total += (x2 - x1) * (y2 - y1) * 3
        return total


def _parse_reference(meta: dict) -> tuple[str, int, int, int, list[tuple[int, int, int, int]]]:
    version = str(meta["version"])
    width, height, n = int(meta["width"]), int(meta["height"]), int(meta["frames"])
    if int(meta.get("fps", 25)) != 25:
        raise ValueError(f"avatar reference is {meta.get('fps')} fps; the call runs at 25")
    if n <= 0 or width <= 0 or height <= 0:
        raise ValueError("avatar reference is empty")
    boxes = [tuple(int(v) for v in b) for b in meta["boxes"]]
    if len(boxes) != n:
        raise ValueError(f"avatar reference has {n} frames but {len(boxes)} boxes")
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"avatar box {(x1, y1, x2, y2)} is outside the {width}x{height} frame")
    return version, width, height, n, boxes  # type: ignore[return-value]


class RemoteAvatar:
    def __init__(self, base_url: str, width: int = 1280, height: int = 720,
                 timeout_s: float = 5.0, retry_s: float = 5.0, prefetch: int = 4,
                 cache_frames: int = 16, start: bool = True):
        self.base = base_url.rstrip("/")
        self.width, self.height = width, height
        self.retry_s = retry_s
        self.prefetch = prefetch
        self._timeout = httpx.Timeout(timeout_s, connect=3.0)
        self._stream = uuid.uuid4().hex[:12]
        self._ref: _Reference | None = None
        self._decoder = _JpegDecoder()
        self._cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._cache_size = max(cache_frames, prefetch + 2)
        self._cache_lock = threading.Lock()
        self._pending: set[tuple[str, int]] = set()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatar-prefetch")
        self._placeholder = np.full((height, width, 3), 24, dtype=np.uint8)
        self._client: httpx.AsyncClient | None = None
        self._reload = threading.Event()
        self._stop = threading.Event()
        self._failing = False
        self._loader: threading.Thread | None = None
        if start:
            self.start()

    # ------------------------------------------------------------------ loading
    @property
    def ready(self) -> bool:
        return self._ref is not None

    @property
    def version(self) -> str | None:
        return self._ref.version if self._ref else None

    def start(self) -> None:
        if self._loader is None:
            self._loader = threading.Thread(target=self._load_loop, name="avatar-loader", daemon=True)
            self._loader.start()

    def close(self) -> None:
        self._stop.set()
        self._reload.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    async def aclose(self) -> None:
        self.close()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def load_reference(self) -> bool:
        """Fetch the reference once. Returns False if the service is not ready."""
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=3.0)) as client:
            resp = client.get(self.base + "/v1/reference")
            if resp.status_code == 503:
                progress = resp.json().get("progress") if resp.content else None
                log.info("avatar service is preparing the reference video (progress %s)", progress)
                return False
            resp.raise_for_status()
            version, width, height, n, boxes = _parse_reference(resp.json())
            if self._ref is not None and self._ref.version == version:
                return True
            jpegs = []
            for i in range(n):
                r = client.get(f"{self.base}/v1/reference/frames/{i}.jpg")
                r.raise_for_status()
                jpegs.append(r.content)
            first = self._decoder.decode(jpegs[0])
            if first.shape != (height, width, 3):
                raise ValueError(f"avatar frame 0 is {first.shape}, expected {(height, width, 3)}")
        self.width, self.height = width, height
        self._placeholder = np.full((height, width, 3), 24, dtype=np.uint8)
        self._ref = _Reference(version, width, height, jpegs, boxes)
        log.info("avatar reference loaded: %d frames %dx%d, version %s", n, width, height, version)
        return True

    def _load_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.load_reference():
                    self._reload.clear()
                    self._reload.wait()  # until a version change or close()
                    continue
            except Exception as exc:  # network, bad metadata, bad JPEG
                log.warning("avatar reference not loaded yet: %s", exc)
            self._stop.wait(self.retry_s)

    # ------------------------------------------------------------------ frames
    def _decode(self, ref: _Reference, index: int) -> np.ndarray:
        key = (ref.version, index)
        with self._cache_lock:
            frame = self._cache.get(key)
            if frame is not None:
                self._cache.move_to_end(key)
                return frame
        frame = self._decoder.decode(ref.jpegs[index])
        frame.flags.writeable = False  # shared between ticks; callers copy before drawing
        with self._cache_lock:
            self._cache[key] = frame
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return frame

    def _prefetch(self, ref: _Reference, cycle: int) -> None:
        for k in range(1, self.prefetch + 1):
            key = (ref.version, (cycle + k) % ref.frames)
            with self._cache_lock:
                if key in self._cache or key in self._pending:
                    continue
                self._pending.add(key)
            try:
                self._pool.submit(self._prefetch_one, ref, key)
            except RuntimeError:  # pool shut down
                return

    def _prefetch_one(self, ref: _Reference, key: tuple[str, int]) -> None:
        try:
            self._decode(ref, key[1])
        except Exception:
            pass
        finally:
            with self._cache_lock:
                self._pending.discard(key)

    def idle_frame(self, cycle: int) -> Frame:
        ref = self._ref
        if ref is None:
            return self._placeholder
        frame = self._decode(ref, cycle % ref.frames)
        self._prefetch(ref, cycle)
        return frame

    def _compose(self, ref: _Reference, start_cycle: int, n: int, body: bytes) -> list[Frame]:
        out: list[Frame] = []
        pos = 0
        for j in range(n):
            index = (start_cycle + j) % ref.frames
            x1, y1, x2, y2 = ref.boxes[index]
            size = (x2 - x1) * (y2 - y1) * 3
            patch = np.frombuffer(body, dtype=np.uint8, count=size, offset=pos).reshape(y2 - y1, x2 - x1, 3)
            pos += size
            frame = self._decode(ref, index).copy()
            frame[y1:y2, x1:x2] = patch
            out.append(frame)
        return out

    def _unsynced(self, start_cycle: int, n: int) -> list[Frame]:
        return [self.idle_frame(start_cycle + j) for j in range(n)]

    async def render(self, pcm48k: np.ndarray, start_cycle: int) -> list[Frame]:
        n = len(pcm48k) // TICK_SAMPLES
        ref = self._ref
        if n == 0:
            return []
        if ref is None:
            return self._unsynced(start_cycle, n)
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        pcm16 = downsample_48k_to_16k(pcm48k[: n * TICK_SAMPLES])
        frames: list[Frame] = []
        for first in range(0, n, MAX_FRAMES_PER_REQUEST):
            count = min(MAX_FRAMES_PER_REQUEST, n - first)
            audio = pcm16[first * SAMPLES_16K_PER_FRAME:(first + count) * SAMPLES_16K_PER_FRAME]
            frames.extend(await self._render_part(ref, audio, start_cycle + first, count))
        return frames

    async def _render_part(self, ref: _Reference, pcm16: np.ndarray, start_cycle: int, n: int) -> list[Frame]:
        assert self._client is not None
        try:
            resp = await self._client.post(
                self.base + "/v1/render",
                params={"start_cycle": start_cycle % ref.frames, "stream": self._stream},
                content=np.ascontiguousarray(pcm16, dtype="<i2").tobytes(),
                headers={"Content-Type": "application/octet-stream"},
            )
            if resp.status_code != 200:
                if resp.status_code == 503:
                    self._reload.set()
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            version = resp.headers.get("X-Reference-Version")
            if version and version != ref.version:
                self._reload.set()
                raise RuntimeError(f"reference changed on the service ({ref.version} -> {version}); reloading")
            if int(resp.headers.get("X-Frames", n)) != n or len(resp.content) != ref.patch_bytes(start_cycle, n):
                raise RuntimeError("render response does not match the reference boxes")
            frames = await asyncio.to_thread(self._compose, ref, start_cycle, n, resp.content)
        except Exception as exc:
            if not self._failing:
                log.warning("avatar render failed, showing the idle loop instead: %s", exc)
                self._failing = True
            return self._unsynced(start_cycle, n)
        if self._failing:
            log.info("avatar render recovered")
            self._failing = False
        return frames
