"""Embedders. ``HashEmbedder`` is a deterministic stand-in until a real model is served."""
from __future__ import annotations

import zlib
from typing import Protocol, Sequence

import numpy as np

from .textutil import STOPWORDS, tokens


class Embedder(Protocol):
    id: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """float32 array of shape (n, dim) with L2-normalised rows."""
        ...


class HashEmbedder:
    """Signed feature hashing of word unigrams and character trigrams."""

    def __init__(self, dim: int = 256):
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.id = f"hash-{dim}"

    def _add(self, vec: np.ndarray, feature: str, weight: float) -> None:
        h = zlib.crc32(feature.encode("utf-8"))
        sign = -1.0 if (h >> 31) & 1 else 1.0
        vec[h % self.dim] += sign * weight

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            row = out[i]
            for tok in tokens(text):
                if tok in STOPWORDS:
                    continue
                self._add(row, "w:" + tok, 1.0)
                padded = f" {tok} "
                for j in range(len(padded) - 2):
                    self._add(row, "t:" + padded[j : j + 3], 0.5)
            norm = float(np.linalg.norm(row))
            if norm > 0:
                row /= norm
        return out
