"""Model-specific code: a CPU fake for tests and the real MuseTalk 1.5 backend.

Backend interface used by the server and by ``reference.prepare_reference``
(the server tests only ever use ``FakeBackend``):
    name: str                                         "fake" | "musetalk"
    signature() -> str                                part of the cache key: changes when the prepared data would
    load() -> None                                    blocking, heavy: load models
    prepare(frames, progress, state_dir) -> [box]     frames: M BGR uint8 base frames (JPEG-decoded).
                                                      Computes (or loads from ``state_dir``) the per-frame data and
                                                      returns the M base boxes (x1, y1, x2, y2), x2/y2 exclusive,
                                                      inside the frame. May save its data under ``state_dir``.
    render(start_cycle, audio, n_ctx) -> [patch]      audio: int16 mono 16 kHz, a multiple of 640 samples, whose
                                                      first n_ctx*640 samples are left context (already played).
                                                      Returns one RGB uint8 patch (y2-y1, x2-x1, 3) per *new* frame,
                                                      for cycle frames start_cycle, start_cycle+1, ... (mod N).
    warmup() -> None                                  after prepare

MuseTalk 1.5, upstream commit c7513c27150a86d8c11222a5058940269fd06196 of TMElyralab/MuseTalk (MIT). Read from:
  scripts/realtime_inference.py   the Avatar class (prepare_material, process_frames) and the model setup in __main__
  musetalk/utils/utils.py         load_all_model, datagen
  musetalk/utils/audio_processor.py   AudioProcessor.get_audio_feature / get_whisper_chunk
  musetalk/utils/preprocessing.py     get_landmark_and_bbox (module level: loads DWPose and S3FD from relative paths)
  musetalk/utils/blending.py          get_image_prepare_material, get_image_blending
  musetalk/utils/face_parsing/        FaceParsing (loads ./models/face-parse-bisent/* from relative paths)
  musetalk/models/vae.py              VAE.get_latents_for_unet, decode_latents
Upstream hard-codes ``./models/...`` and ``./musetalk/utils/dwpose/...`` relative to the working directory, so the
backend builds a writable work dir with two symlinks (``models`` -> AVATAR_MODELS_DIR, ``musetalk`` -> the clone's
``musetalk`` package) and chdirs into it before the first MuseTalk import. No upstream file is modified.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

import cv2
import numpy as np

from .reference import Box, AvatarReferenceError, cycle_base_index

if TYPE_CHECKING:
    from .server import Settings

log = logging.getLogger("avatar.backend")

SAMPLES_PER_FRAME = 640  # 40 ms at 16 kHz
MUSETALK_COMMIT = os.environ.get("MUSETALK_COMMIT", "c7513c27150a86d8c11222a5058940269fd06196")
Progress = Callable[[float], None]


# --------------------------------------------------------------------------------------------------- fake backend
class FakeBackend:
    """CPU-only stand-in. The "face box" is a small rectangle that wobbles with the frame index; the "render" is that
    region of the reference frame, brightened and with a dark mouth ellipse that opens in proportion to the audio
    RMS of the frame and of the frame before it (so the left audio context changes the output)."""

    name = "fake"

    def __init__(self) -> None:
        self._frames: list[np.ndarray] = []
        self._boxes: list[Box] = []

    def signature(self) -> str:
        return "fake-1"

    def load(self) -> None:
        pass

    def warmup(self) -> None:
        pass

    def prepare(self, frames: Sequence[np.ndarray], progress: Progress, state_dir: Path) -> list[Box]:
        h, w = frames[0].shape[:2]
        bw, bh = max(8, w // 4), max(8, h // 4)
        boxes: list[Box] = []
        for i in range(len(frames)):
            x1 = min(max(0, w // 2 - bw // 2 + (i % 5 - 2) * 2), w - bw)
            y1 = min(max(0, int(h * 0.45) - bh // 2), h - bh)
            boxes.append((x1, y1, x1 + bw, y1 + bh))
            progress((i + 1) / len(frames))
        self._frames = list(frames)
        self._boxes = boxes
        return list(boxes)

    def render(self, start_cycle: int, audio: np.ndarray, n_ctx: int) -> list[np.ndarray]:
        a = audio.astype(np.float32) / 32768.0
        n_total = len(a) // SAMPLES_PER_FRAME
        m = len(self._frames)
        patches = []
        for j in range(n_ctx, n_total):
            window = a[max(0, (j - 1) * SAMPLES_PER_FRAME):(j + 1) * SAMPLES_PER_FRAME]
            openness = float(min(1.0, math.sqrt(float(np.mean(window ** 2))) * 8.0))
            base = cycle_base_index(start_cycle + (j - n_ctx), m)
            x1, y1, x2, y2 = self._boxes[base]
            patch = self._frames[base][y1:y2, x1:x2, ::-1].astype(np.float32)
            patch = np.clip(patch * (1.0 + 0.5 * openness), 0, 255).astype(np.uint8)
            patch = np.ascontiguousarray(patch)
            bh, bw = patch.shape[:2]
            if openness > 0.02:
                cv2.ellipse(patch, (bw // 2, int(bh * 0.75)), (max(1, bw // 4), max(1, int(bh * 0.2 * openness))),
                            0, 0, 360, (20, 0, 0), -1)
            patches.append(patch)
        return patches


# ------------------------------------------------------------------------------------------------ MuseTalk backend
class MuseTalkBackend:
    """MuseTalk 1.5 (UNet ``musetalkV15``, fp16, timestep 0, ``jaw`` blend mask, ``extra_margin`` below the chin)."""

    name = "musetalk"
    CROP_EXPAND = 1.5  # get_image_prepare_material's default ``expand``; part of the cache key
    CHEEK_WIDTH = 90   # realtime_inference.py default for left/right cheek width
    CHUNK = 25         # frames per get_landmark_and_bbox call, for progress reporting

    def __init__(self, s: "Settings") -> None:
        self.s = s
        self.device = None
        self._m = 0

    def signature(self) -> str:
        s = self.s
        return (f"musetalk-v15|{MUSETALK_COMMIT}|margin={s.extra_margin}|parsing={s.parsing_mode}"
                f"|cheek={self.CHEEK_WIDTH}|expand={self.CROP_EXPAND}")

    # ---- paths
    def _models(self) -> Path:
        return Path(self.s.models_dir)

    def _setup_workdir(self) -> Path:
        work = Path(self.s.workdir)
        work.mkdir(parents=True, exist_ok=True)
        links = {"models": self._models(), "musetalk": Path(self.s.musetalk_dir) / "musetalk"}
        for name, target in links.items():
            if not target.is_dir():
                raise RuntimeError(f"{target} does not exist (AVATAR_MODELS_DIR / AVATAR_MUSETALK_DIR wrong?)")
            link = work / name
            if link.is_symlink():
                if Path(os.readlink(link)) == target:
                    continue
                link.unlink()
            elif link.exists():
                raise RuntimeError(f"{link} exists and is not a symlink")
            link.symlink_to(target, target_is_directory=True)
        os.chdir(work)  # upstream opens ./models/... and ./musetalk/utils/dwpose/... relative to the cwd
        if self.s.musetalk_dir not in sys.path:
            sys.path.insert(0, self.s.musetalk_dir)
        return work

    def _check_files(self) -> None:
        m = self._models()
        need = ["musetalkV15/unet.pth", "musetalkV15/musetalk.json", "sd-vae/config.json",
                "whisper/config.json", "whisper/preprocessor_config.json", "dwpose/dw-ll_ucoco_384.pth",
                "face-parse-bisent/79999_iter.pth", "face-parse-bisent/resnet18-5c106cde.pth"]
        missing = [p for p in need if not (m / p).is_file()]
        if missing:
            raise RuntimeError(f"MuseTalk weights missing under {m}: {', '.join(missing)}")

    # ---- load models (the part needed for rendering)
    def load(self) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("MuseTalk needs a CUDA GPU (torch.cuda.is_available() is False)")
        self._check_files()
        self._workdir = self._setup_workdir()
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.utils.utils import load_all_model
        from transformers import WhisperModel

        self.torch = torch
        self.device = torch.device("cuda:0")
        m = self._models()
        vae, unet, pe = load_all_model(
            unet_model_path=str(m / "musetalkV15" / "unet.pth"),
            vae_type="sd-vae",  # upstream joins this with ./models
            unet_config=str(m / "musetalkV15" / "musetalk.json"),
            device=self.device,
        )
        self.timesteps = torch.tensor([0], device=self.device)
        self.pe = pe.half().to(self.device)
        vae.vae = vae.vae.half().to(self.device)
        unet.model = unet.model.half().to(self.device).eval()
        self.vae, self.unet = vae, unet
        self.audio_processor = AudioProcessor(feature_extractor_path=str(m / "whisper"))
        self.weight_dtype = unet.model.dtype
        whisper = WhisperModel.from_pretrained(str(m / "whisper"))
        self.whisper = whisper.to(device=self.device, dtype=self.weight_dtype).eval()
        self.whisper.requires_grad_(False)
        log.info("musetalk models loaded", extra={"fields": {"commit": MUSETALK_COMMIT}})

    # ---- reference preparation
    def prepare(self, frames: Sequence[np.ndarray], progress: Progress, state_dir: Path) -> list[Box]:
        state = Path(state_dir) / "musetalk"
        if (state / "ok").is_file():
            data = self._load_state(state)
            log.info("musetalk state loaded from cache")
        else:
            data = self._compute_state(frames, progress)
            self._save_state(state, data)
        bboxes, crop_boxes, masks, latents = data
        return self._install(frames, bboxes, crop_boxes, masks, latents)

    def _compute_state(self, frames: Sequence[np.ndarray], progress: Progress):
        torch = self.torch
        h, w = frames[0].shape[:2]
        m = len(frames)
        # Importing preprocessing loads DWPose and S3FD (module level, cwd-relative paths).
        from musetalk.utils.blending import get_image_prepare_material
        from musetalk.utils.face_parsing import FaceParsing
        from musetalk.utils.preprocessing import coord_placeholder, get_landmark_and_bbox

        # 1. face boxes (get_landmark_and_bbox reads image files, so write lossless PNGs)
        raw: list = []
        with tempfile.TemporaryDirectory(dir=self._workdir) as tmp:
            paths = []
            for i, f in enumerate(frames):
                p = os.path.join(tmp, f"{i:08d}.png")
                cv2.imwrite(p, f)
                paths.append(p)
            for c0 in range(0, m, self.CHUNK):
                chunk = paths[c0:c0 + self.CHUNK]
                try:
                    coords, _ = get_landmark_and_bbox(chunk, 0)  # bbox_shift is 0 for v1.5
                except ZeroDivisionError:  # upstream's summary print divides by the face count: no face in chunk
                    coords = [coord_placeholder] * len(chunk)
                raw.extend(coords)
                progress(0.5 * min(1.0, (c0 + self.CHUNK) / m))
        found = [i for i, b in enumerate(raw) if tuple(b) != coord_placeholder]
        if not found:
            raise AvatarReferenceError("no face detected in the reference video")
        if len(found) < m:
            log.warning("frames without a detected face reuse the nearest detection",
                        extra={"fields": {"missing": m - len(found), "frames": m}})
        bboxes: list[Box] = []
        for i in range(m):
            src = raw[min(found, key=lambda j: (abs(j - i), j))]
            x1, y1, x2, y2 = (int(v) for v in src)
            y2 = min(y2 + self.s.extra_margin, h)  # v1.5 extra_margin (realtime_inference.py)
            x1, y1, x2 = max(0, x1), max(0, y1), min(w, x2)
            if x2 <= x1 or y2 <= y1:
                raise AvatarReferenceError(f"unusable face box {src} in frame {i}")
            bboxes.append((x1, y1, x2, y2))

        # 2. VAE latents of the cropped face (masked-lower-half + reference, 8 channels)
        latents = []
        with torch.no_grad():
            for i, (x1, y1, x2, y2) in enumerate(bboxes):
                crop = frames[i][y1:y2, x1:x2]
                resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)
                latents.append(self.vae.get_latents_for_unet(resized))
                progress(0.5 + 0.2 * (i + 1) / m)
        latents_t = torch.cat(latents, dim=0).cpu()

        # 3. blend masks from face parsing
        fp = FaceParsing(left_cheek_width=self.CHEEK_WIDTH, right_cheek_width=self.CHEEK_WIDTH)
        masks, crop_boxes = [], []
        for i, b in enumerate(bboxes):
            mask, crop_box = get_image_prepare_material(frames[i], list(b), fp=fp, mode=self.s.parsing_mode)
            masks.append(np.asarray(mask, dtype=np.uint8))
            crop_boxes.append(tuple(int(v) for v in crop_box))
            progress(0.7 + 0.3 * (i + 1) / m)
        del fp
        torch.cuda.empty_cache()
        return bboxes, crop_boxes, masks, latents_t

    def _save_state(self, state: Path, data) -> None:
        bboxes, crop_boxes, masks, latents = data
        state.mkdir(parents=True, exist_ok=True)
        (state / "boxes.json").write_text(json.dumps({"bboxes": bboxes, "crop_boxes": crop_boxes}))
        np.savez_compressed(state / "masks.npz", **{f"m{i}": mk for i, mk in enumerate(masks)})
        self.torch.save(latents, state / "latents.pt")
        (state / "ok").write_text("1")

    def _load_state(self, state: Path):
        info = json.loads((state / "boxes.json").read_text())
        npz = np.load(state / "masks.npz")
        masks = [npz[f"m{i}"] for i in range(len(info["bboxes"]))]
        latents = self.torch.load(state / "latents.pt", map_location="cpu")
        return ([tuple(b) for b in info["bboxes"]], [tuple(b) for b in info["crop_boxes"]], masks, latents)

    def _install(self, frames, bboxes, crop_boxes, masks, latents) -> list[Box]:
        h, w = frames[0].shape[:2]
        m = len(frames)
        if not (len(bboxes) == len(crop_boxes) == len(masks) == latents.shape[0] == m):
            raise AvatarReferenceError("musetalk state does not match the frame count")
        self._m = m
        self._bboxes, self._crop_boxes, self._masks = bboxes, crop_boxes, masks
        self._latents = latents.to(self.device)
        # The contract box is the area the blend touches: upstream's crop_box (1.5x the face, square), cut to the
        # frame. The sub-images below are what get_image_blending is run on, so patches have exactly this size.
        self._boxes: list[Box] = []
        self._subs: list[np.ndarray] = []
        for f, (cx1, cy1, cx2, cy2) in zip(frames, crop_boxes):
            b = (max(0, cx1), max(0, cy1), min(w, cx2), min(h, cy2))
            self._boxes.append(b)
            self._subs.append(np.ascontiguousarray(f[b[1]:b[3], b[0]:b[2]]))
        return list(self._boxes)

    # ---- rendering
    def warmup(self) -> None:
        self.render(0, np.zeros(5 * SAMPLES_PER_FRAME, dtype=np.int16), 0)

    def render(self, start_cycle: int, audio: np.ndarray, n_ctx: int) -> list[np.ndarray]:
        from musetalk.utils.blending import get_image_blending

        torch = self.torch
        n_total = len(audio) // SAMPLES_PER_FRAME
        n = n_total - n_ctx
        # Whisper features. Same as AudioProcessor.get_audio_feature without librosa.load(path): int16 -> float in
        # [-1, 1], one <=30 s segment through the feature extractor. 320 zero samples are appended so that
        # get_whisper_chunk's floor(len/16000*25) is exactly n_total (it would be a float-rounding coin toss for a
        # whole multiple of 640); the extra half frame only adds one near-silent 20 ms whisper step.
        wav = np.concatenate([audio.astype(np.float32) / 32768.0, np.zeros(SAMPLES_PER_FRAME // 2, np.float32)])
        feats = self.audio_processor.feature_extractor(
            wav, return_tensors="pt", sampling_rate=16000).input_features.to(dtype=self.weight_dtype)
        with torch.no_grad():
            chunks = self.audio_processor.get_whisper_chunk(
                [feats], self.device, self.weight_dtype, self.whisper, len(wav), fps=25,
                audio_padding_length_left=2, audio_padding_length_right=2)  # [n_total, 50, 384]
            if chunks.shape[0] != n_total:
                raise RuntimeError(f"whisper chunks {chunks.shape[0]} != frames {n_total}")
            base = [cycle_base_index(start_cycle + j, self._m) for j in range(n)]
            patches: list[np.ndarray] = []
            step = max(1, self.s.batch_size)
            for b0 in range(0, n, step):
                sel = base[b0:b0 + step]
                audio_feature = self.pe(chunks[n_ctx + b0:n_ctx + b0 + len(sel)])
                lat = self._latents[torch.as_tensor(sel, device=self.device)].to(dtype=self.unet.model.dtype)
                pred = self.unet.model(lat, self.timesteps, encoder_hidden_states=audio_feature).sample
                recon = self.vae.decode_latents(pred.to(device=self.device, dtype=self.vae.vae.dtype))  # BGR uint8
                for bi, res in zip(sel, recon):
                    patches.append(self._blend(bi, res, get_image_blending))
        return patches

    def _blend(self, bi: int, res_bgr: np.ndarray, get_image_blending) -> np.ndarray:
        x1, y1, x2, y2 = self._bboxes[bi]
        face = cv2.resize(res_bgr.astype(np.uint8), (x2 - x1, y2 - y1))
        ox, oy, _, _ = self._boxes[bi]
        cx1, cy1, cx2, cy2 = self._crop_boxes[bi]
        out = get_image_blending(self._subs[bi], face, (x1 - ox, y1 - oy, x2 - ox, y2 - oy),
                                 self._masks[bi], [cx1 - ox, cy1 - oy, cx2 - ox, cy2 - oy])
        return np.ascontiguousarray(out[:, :, ::-1])
