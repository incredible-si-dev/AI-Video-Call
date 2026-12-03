"""Clients for the STT, TTS and embedding containers."""
from __future__ import annotations

from typing import AsyncIterator, Sequence

import httpx
import numpy as np


def _fail(service: str, resp: httpx.Response, body: bytes | None = None) -> RuntimeError:
    text = (body if body is not None else resp.content).decode("utf-8", "replace")[:300]
    return RuntimeError(f"{service} returned HTTP {resp.status_code}: {text}")


class RemoteSTT:
    def __init__(self, base_url: str, timeout_s: float = 15.0, initial_prompt: str = ""):
        self.url = base_url.rstrip("/") + "/transcribe"
        self.initial_prompt = initial_prompt
        self._timeout = httpx.Timeout(timeout_s, connect=5.0)
        self._client: httpx.AsyncClient | None = None

    async def transcribe(self, pcm16k: np.ndarray, language: str) -> str:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        params = {"language": language}
        if self.initial_prompt:
            params["initial_prompt"] = self.initial_prompt
        body = np.ascontiguousarray(pcm16k, dtype="<i2").tobytes()
        resp = await self._client.post(self.url, params=params, content=body,
                                       headers={"Content-Type": "application/octet-stream"})
        if resp.status_code != 200:
            raise _fail("stt", resp)
        return str(resp.json().get("text", ""))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class RemoteTTS:
    """Streams int16 PCM from the TTS container. ``sample_rate`` holds the engine's
    default until a response arrives, then the rate the service reported."""

    _DEFAULT_RATES = {"kokoro": 24_000, "piper": 22_050}

    def __init__(self, base_url: str, engine: str = "kokoro", voice: str | None = None,
                 speed: float | None = None, timeout_s: float = 30.0):
        self.url = base_url.rstrip("/") + "/synthesize"
        self.engine = engine
        self.voice = voice
        self.speed = speed
        self.sample_rate = self._DEFAULT_RATES.get(engine, 24_000)
        self._timeout = httpx.Timeout(timeout_s, connect=5.0)
        self._client: httpx.AsyncClient | None = None

    async def synthesize(self, text: str) -> AsyncIterator[np.ndarray]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        payload: dict = {"text": text, "engine": self.engine}
        if self.voice:
            payload["voice"] = self.voice
        if self.speed:
            payload["speed"] = self.speed
        # Leaving the block (end, aclose() or cancellation) drops the connection,
        # which tells the service to stop generating.
        async with self._client.stream("POST", self.url, json=payload) as resp:
            if resp.status_code != 200:
                raise _fail("tts", resp, await resp.aread())
            rate = resp.headers.get("X-Sample-Rate")
            if not rate or not rate.isdigit():
                raise RuntimeError("tts response has no valid X-Sample-Rate header")
            self.sample_rate = int(rate)
            carry = b""
            async for raw in resp.aiter_bytes():
                data = carry + raw
                usable = len(data) - (len(data) % 2)
                carry = data[usable:]
                if usable:
                    yield np.frombuffer(data[:usable], dtype="<i2").astype(np.int16)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class RemoteEmbedder:
    """Knowledge-index embedder backed by the bge-m3 container (sync: the index is)."""

    id = "bge-m3"
    dim = 1024

    def __init__(self, base_url: str, timeout_s: float = 60.0, batch_size: int = 32):
        self.url = base_url.rstrip("/") + "/embed"
        self.batch_size = batch_size
        self._client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=5.0))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            resp = self._client.post(self.url, json={"texts": batch})
            if resp.status_code != 200:
                raise _fail("embed", resp)
            data = resp.json()
            if data.get("id") != self.id or data.get("dim") != self.dim:
                raise RuntimeError(f"embed service reports {data.get('id')!r}/{data.get('dim')}, expected {self.id}/{self.dim}")
            vecs = np.asarray(data["vectors"], dtype=np.float32)
            if vecs.shape != (len(batch), self.dim):
                raise RuntimeError(f"embed service returned shape {vecs.shape}, expected {(len(batch), self.dim)}")
            out[start:start + len(batch)] = vecs
        return out

    def close(self) -> None:
        self._client.close()
