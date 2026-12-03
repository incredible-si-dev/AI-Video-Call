"""Reference preparation shared by all backends.

Steps (see ``prepare_reference``):
1. hash the video file (sha256) and derive ``version`` from the hash plus every setting that changes the result;
2. if ``<cache>/<version>/`` exists, reuse it;
3. otherwise read at most ``max_seconds`` of video, resample to 25 fps, letterbox to width x height,
   round-trip every frame through JPEG (the JPEG bytes are what ``/v1/reference/frames/{i}.jpg`` serves, and the
   decoded pixels are what the backend blends onto, so a pasted patch matches the frame the orchestrator holds),
   let the backend compute its per-frame data (face boxes, latents, masks), and publish the directory atomically.

The ping-pong cycle is the base clip (M frames) followed by the same frames reversed: N = 2M, cycle frame c is
base frame c for c < M and 2M-1-c otherwise. Only the M base frames are stored.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from .server import Settings

log = logging.getLogger("avatar.reference")

FPS = 25
CACHE_FORMAT = 1  # bump when the cache layout or the preparation maths change
Box = tuple[int, int, int, int]
Progress = Callable[[float], None]


class AvatarReferenceError(Exception):
    """The reference video cannot be used (missing, unreadable, no face, ...)."""


def cycle_base_index(c: int, m: int) -> int:
    """Base frame shown at cycle frame ``c`` (any integer) of a ping-pong cycle of 2*m frames."""
    c %= 2 * m
    return c if c < m else 2 * m - 1 - c


@dataclass
class Reference:
    version: str
    fps: int
    width: int
    height: int
    base_jpegs: list[bytes]
    base_boxes: list[Box]

    @property
    def base_count(self) -> int:
        return len(self.base_jpegs)

    @property
    def frames(self) -> int:
        return 2 * len(self.base_jpegs)

    def base_index(self, c: int) -> int:
        return cycle_base_index(c, len(self.base_jpegs))

    def jpeg(self, c: int) -> bytes:
        return self.base_jpegs[self.base_index(c)]

    def box(self, c: int) -> Box:
        return self.base_boxes[self.base_index(c)]

    def cycle_boxes(self) -> list[Box]:
        return [self.box(c) for c in range(self.frames)]

    def describe(self) -> dict:
        return {"version": self.version, "fps": self.fps, "width": self.width, "height": self.height,
                "frames": self.frames, "boxes": [list(b) for b in self.cycle_boxes()]}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reference_version(video_sha256: str, s: "Settings", backend_signature: str) -> str:
    settings = {"format": CACHE_FORMAT, "fps": FPS, "width": s.width, "height": s.height,
                "max_seconds": s.max_seconds, "jpeg_quality": s.jpeg_quality, "backend": backend_signature}
    blob = video_sha256 + json.dumps(settings, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if (w, h) == (width, height):
        return frame
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x0, y0 = (width - nw) // 2, (height - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def read_video(path: Path, max_seconds: float, width: int, height: int) -> list[np.ndarray]:
    """First ``max_seconds`` of the video as BGR frames at 25 fps (nearest source frame), letterboxed."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AvatarReferenceError(f"cannot open reference video {path}")
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or not math.isfinite(src_fps) or src_fps <= 0:
            src_fps = float(FPS)
        limit = int(math.ceil(max_seconds * src_fps)) + 1
        src: list[np.ndarray] = []
        while len(src) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            src.append(frame)
    finally:
        cap.release()
    if not src:
        raise AvatarReferenceError(f"no frames could be decoded from {path}")
    duration = min(len(src) / src_fps, max_seconds)
    count = max(1, int(math.floor(duration * FPS + 1e-9)))
    out = []
    for k in range(count):
        i = min(len(src) - 1, int(round(k * src_fps / FPS)))
        out.append(letterbox(src[i], width, height))
    return out


def jpeg_roundtrip(frames: Sequence[np.ndarray], quality: int) -> tuple[list[bytes], list[np.ndarray]]:
    jpegs, decoded = [], []
    for f in frames:
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise AvatarReferenceError("JPEG encoding failed")
        b = buf.tobytes()
        jpegs.append(b)
        decoded.append(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR))
    return jpegs, decoded


def validate_boxes(boxes: Sequence[Box], width: int, height: int) -> list[Box]:
    out = []
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = (int(v) for v in b)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise AvatarReferenceError(f"box {i} {b} is empty or outside the {width}x{height} frame")
        out.append((x1, y1, x2, y2))
    return out


def _load_cached(root: Path, version: str, backend, progress: Progress) -> Reference:
    meta = json.loads((root / "meta.json").read_text())
    if meta.get("version") != version or meta.get("format") != CACHE_FORMAT:
        raise AvatarReferenceError("cache metadata does not match")
    m = int(meta["base_frames"])
    jpegs = [(root / "frames" / f"{i:05d}.jpg").read_bytes() for i in range(m)]
    frames = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in jpegs]
    boxes = backend.prepare(frames, progress, root)
    return Reference(version, meta["fps"], meta["width"], meta["height"], jpegs,
                     validate_boxes(boxes, meta["width"], meta["height"]))


def prepare_reference(s: "Settings", backend, progress: Progress) -> Reference:
    """Build (or load from the cache) the reference. Blocking: run it in a thread. ``progress`` gets 0..1."""
    path = Path(s.reference)
    if not path.is_file():
        raise AvatarReferenceError(f"reference video not found: {path}")
    progress(0.0)
    version = reference_version(sha256_file(path), s, backend.signature())
    cache_root = Path(s.cache_dir)
    final = cache_root / version
    if final.is_dir():
        try:
            ref = _load_cached(final, version, backend, lambda p: progress(0.05 + 0.95 * p))
            log.info("reference loaded from cache", extra={"fields": {"version": version, "frames": ref.frames}})
            return ref
        except Exception as exc:
            log.warning("cache entry unusable, rebuilding",
                        extra={"fields": {"version": version, "error": repr(exc)}})
            shutil.rmtree(final, ignore_errors=True)

    log.info("preparing reference", extra={"fields": {"version": version, "video": str(path)}})
    frames = read_video(path, s.max_seconds, s.width, s.height)
    jpegs, decoded = jpeg_roundtrip(frames, s.jpeg_quality)
    progress(0.05)

    cache_root.mkdir(parents=True, exist_ok=True)
    partial = cache_root / f"{version}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    (partial / "frames").mkdir(parents=True)
    try:
        for i, b in enumerate(jpegs):
            (partial / "frames" / f"{i:05d}.jpg").write_bytes(b)
        boxes = validate_boxes(backend.prepare(decoded, lambda p: progress(0.05 + 0.95 * p), partial),
                               s.width, s.height)
        (partial / "meta.json").write_text(json.dumps({
            "format": CACHE_FORMAT, "version": version, "fps": FPS, "width": s.width, "height": s.height,
            "base_frames": len(jpegs)}))
        try:
            partial.rename(final)
        except OSError:  # a concurrent process published the same version first
            if not final.is_dir():
                raise
            shutil.rmtree(partial, ignore_errors=True)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    progress(1.0)
    ref = Reference(version, FPS, s.width, s.height, jpegs, boxes)
    log.info("reference prepared", extra={"fields": {"version": version, "frames": ref.frames}})
    return ref
