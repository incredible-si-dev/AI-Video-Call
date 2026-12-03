"""The only module that touches the model: bge-m3 dense embeddings through
sentence-transformers. (FlagEmbedding would only add the sparse/ColBERT outputs,
which the knowledge index does not use; the dense vector is the same model output.)

Backend interface used by the server:
    embed(texts: list[str]) -> float32 ndarray (n, dim)
    warmup() -> None
    dim: int
"""
from __future__ import annotations

import numpy as np


class BgeM3Backend:
    def __init__(self, model_path: str, device: str = "cuda", fp16: bool = True, max_seq_length: int = 512):
        from sentence_transformers import SentenceTransformer  # heavy import, only inside the container

        self._model = SentenceTransformer(model_path, device=device)
        if fp16 and device.startswith("cuda"):
            self._model.half()
        self._model.max_seq_length = max_seq_length  # longer inputs are truncated by the tokenizer
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, batch_size=len(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)

    def warmup(self) -> None:
        self.embed(["warm-up"])
