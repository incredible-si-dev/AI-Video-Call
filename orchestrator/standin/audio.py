"""Audio conventions and small PCM helpers.

Inbound call audio is 16 kHz mono int16 (what VAD and STT want).
Outbound bot audio is 48 kHz mono int16, cut into 40 ms ticks: one tick is
exactly one video frame at 25 fps, which is what keeps audio and video in step.
"""
from __future__ import annotations

import numpy as np

IN_RATE = 16_000
OUT_RATE = 48_000
FPS = 25
TICK_SAMPLES = OUT_RATE // FPS  # 1920 samples = 40 ms
FRAME_SAMPLES = TICK_SAMPLES // 2  # 960 samples = 20 ms, one WebRTC audio frame

EMPTY = np.zeros(0, dtype=np.int16)


def rms(pcm: np.ndarray) -> float:
    """Root-mean-square level on a 0..1 scale."""
    if len(pcm) == 0:
        return 0.0
    x = pcm.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x)))


def resample(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resampler. Adequate for speech; engines that need
    better quality should deliver 48 kHz themselves."""
    if src_rate == dst_rate or len(pcm) == 0:
        return pcm.astype(np.int16, copy=False)
    n_out = int(round(len(pcm) * dst_rate / src_rate))
    x_out = np.arange(n_out, dtype=np.float64) * (src_rate / dst_rate)
    out = np.interp(x_out, np.arange(len(pcm), dtype=np.float64), pcm.astype(np.float64))
    return np.clip(out, -32768, 32767).astype(np.int16)


def downsample_48k_to_16k(pcm: np.ndarray) -> np.ndarray:
    """Average each group of three samples (a crude low-pass plus decimation)."""
    n = len(pcm) - len(pcm) % 3
    if n == 0:
        return EMPTY
    return pcm[:n].astype(np.int32).reshape(-1, 3).mean(axis=1).astype(np.int16)


def pad_to_ticks(pcm: np.ndarray) -> np.ndarray:
    """Zero-pad so the length is a whole number of 40 ms ticks."""
    rem = len(pcm) % TICK_SAMPLES
    if rem == 0:
        return pcm
    return np.concatenate([pcm, np.zeros(TICK_SAMPLES - rem, dtype=np.int16)])
