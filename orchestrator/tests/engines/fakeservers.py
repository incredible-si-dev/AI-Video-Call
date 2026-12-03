"""Local aiohttp servers that mimic the model containers."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer


def sse(obj: Any) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def content_chunk(text: str) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


def tool_chunk(index: int, id: str | None = None, name: str | None = None, args: str | None = None) -> dict:
    fn: dict[str, str] = {}
    if name is not None:
        fn["name"] = name
    if args is not None:
        fn["arguments"] = args
    tc: dict[str, Any] = {"index": index, "function": fn}
    if id is not None:
        tc["id"] = id
        tc["type"] = "function"
    return {"choices": [{"index": 0, "delta": {"tool_calls": [tc]}}]}


class FakeVLLM:
    """Replays one scripted list of SSE payloads (bytes) per request."""

    def __init__(self) -> None:
        self.scripts: list[list[bytes]] = []
        self.requests: list[dict] = []
        self.status = 200
        self.disconnected = asyncio.Event()
        self.endless = False
        self.url = ""

    async def handle(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        if self.status != 200:
            return web.json_response({"error": "boom"}, status=self.status)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        try:
            if self.endless:
                while True:
                    await resp.write(sse(content_chunk("word ")))
                    await asyncio.sleep(0.01)
            for payload in self.scripts.pop(0):
                await resp.write(payload)
                await asyncio.sleep(0)
            await resp.write_eof()
        except (ConnectionResetError, asyncio.CancelledError):
            self.disconnected.set()
            raise
        return resp


class FakeAudioServices:
    """STT, TTS and embed endpoints in one server."""

    def __init__(self) -> None:
        self.url = ""
        self.tts_chunks: list[bytes] = [b"\x01\x00\x02"]  # odd length on purpose
        self.tts_rate = "22050"
        self.tts_status = 200
        self.tts_requests: list[dict] = []
        self.stt_text = "hello there"
        self.stt_status = 200
        self.stt_requests: list[tuple[dict, bytes]] = []
        self.embed_status = 200
        self.embed_id = "bge-m3"
        self.embed_dim = 1024
        self.embed_batches: list[list[str]] = []

    async def stt(self, request: web.Request) -> web.Response:
        self.stt_requests.append((dict(request.query), await request.read()))
        if self.stt_status != 200:
            return web.Response(status=self.stt_status, text="model not loaded")
        return web.json_response({"text": self.stt_text, "language": "en", "duration_s": 1.0, "infer_ms": 5})

    async def tts(self, request: web.Request) -> web.StreamResponse:
        self.tts_requests.append(await request.json())
        if self.tts_status != 200:
            return web.Response(status=self.tts_status, text="nope")
        resp = web.StreamResponse(headers={"X-Sample-Rate": self.tts_rate})
        await resp.prepare(request)
        for c in self.tts_chunks:
            await resp.write(c)
            await asyncio.sleep(0.01)
        await resp.write_eof()
        return resp

    async def embed(self, request: web.Request) -> web.Response:
        texts = (await request.json())["texts"]
        self.embed_batches.append(texts)
        if self.embed_status != 200:
            return web.Response(status=self.embed_status, text="bad")
        vecs = [[1.0] + [0.0] * (self.embed_dim - 1) for _ in texts]
        return web.json_response({"id": self.embed_id, "dim": self.embed_dim, "vectors": vecs})


async def _serve(routes: list) -> TestServer:
    app = web.Application()
    app.add_routes(routes)
    server = TestServer(app)
    await server.start_server()
    return server

