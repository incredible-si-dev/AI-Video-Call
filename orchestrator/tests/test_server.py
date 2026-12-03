"""End to end over real WebRTC on loopback: a Python peer plays the part of the
Windows client against the real server app with fake engines."""
from __future__ import annotations

import asyncio
import fractions
import json
import time

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame

from standin.audio import IN_RATE
from standin.engines.base import Engines
from standin.engines.fake import DrawnAvatar, EnergyVAD, ScriptedLLM, ScriptedSTT, ToneTTS, speech_like
from standin.policy import disclosure
from standin.server import Orchestrator, create_app
from standin.tools.base import ToolRegistry


class CallAudio(MediaStreamTrack):
    """Stands in for the loopback capture: silence, plus whatever is queued."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._queue = np.zeros(0, dtype=np.int16)
        self._start: float | None = None
        self._pts = 0

    def say(self, pcm16k: np.ndarray) -> None:
        self._queue = np.concatenate([self._queue, np.repeat(pcm16k, 3)])  # 16 kHz -> 48 kHz

    async def recv(self) -> AudioFrame:
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._pts += 960
            wait = self._start + self._pts / 48000 - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        chunk, self._queue = self._queue[:960], self._queue[960:]
        if len(chunk) < 960:
            chunk = np.concatenate([chunk, np.zeros(960 - len(chunk), dtype=np.int16)])
        frame = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = 48000, self._pts, fractions.Fraction(1, 48000)
        return frame


class Peer:
    def __init__(self, http: TestClient):
        self.http = http
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.mic = CallAudio()
        self.messages: list[dict] = []
        self.loud_audio_frames = 0
        self.video_frames = 0
        self.video_size: tuple[int, int] | None = None
        self.opened = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

    async def connect(self) -> None:
        self.pc.addTransceiver(self.mic, direction="sendrecv")
        self.pc.addTransceiver("video", direction="recvonly")
        self.channel = self.pc.createDataChannel("control")
        self.channel.on("open", self.opened.set)
        self.channel.on("message", lambda raw: self.messages.append(json.loads(raw)))
        self.pc.on("track", lambda track: self._tasks.append(asyncio.ensure_future(self._consume(track))))
        await self.pc.setLocalDescription(await self.pc.createOffer())
        resp = await self.http.post("/api/offer", json={
            "sdp": self.pc.localDescription.sdp, "type": self.pc.localDescription.type, "client": "windows"})
        assert resp.status == 200
        answer = await resp.json()
        await self.pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
        await asyncio.wait_for(self.opened.wait(), 15)

    async def _consume(self, track) -> None:
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            if track.kind == "audio":
                if np.abs(frame.to_ndarray()).max() > 500:
                    self.loud_audio_frames += 1
            else:
                self.video_frames += 1
                self.video_size = (frame.width, frame.height)

    def send(self, **msg) -> None:
        self.channel.send(json.dumps(msg))

    def of(self, kind: str) -> list[dict]:
        return [m for m in self.messages if m["type"] == kind]

    async def until(self, cond, timeout: float = 20.0) -> None:
        end = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > end:
                raise AssertionError(f"timed out; messages so far: {self.messages[-8:]}")
            await asyncio.sleep(0.02)

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await self.pc.close()


@pytest.fixture
async def server(cfg):
    cfg.server.reconnect_grace_s = 30
    engines = Engines(
        EnergyVAD(), ScriptedSTT(["How is the project going?"]),
        ScriptedLLM(["It is going well."]), ToneTTS(word_ms=40, gap_ms=10), DrawnAvatar(size=64),
    )
    orch = Orchestrator(cfg, engines, ToolRegistry())
    http = TestClient(TestServer(create_app(orch)))
    await http.start_server()
    yield orch, http
    await http.close()


async def test_http_endpoints(server):
    orch, http = server
    assert await (await http.get("/healthz")).json() == {"status": "ok"}
    status = await (await http.get("/api/status")).json()
    assert status["session"] is None and status["engines"]["llm"] == "fake" and status["connected"] is False
    page = await http.get("/")
    assert page.status == 200 and "Stand-in test page" in await page.text()
    assert (await http.post("/api/offer", json={"type": "offer"})).status == 400
    assert (await http.post("/api/offer", json={"sdp": "x", "type": "answer"})).status == 400
    assert (await http.post("/api/offer", json={"sdp": "not sdp", "type": "offer"})).status == 400
    assert (await http.post("/api/knowledge/sync")).status == 409  # knowledge is disabled in this config


async def test_full_call_over_webrtc(server, cfg):
    orch, http = server
    peer = Peer(http)
    try:
        await peer.connect()
        peer.send(type="ping", t0=123.0)
        peer.send(type="start")
        await peer.until(lambda: peer.of("session") and peer.of("pong"))
        assert peer.of("session")[0]["resumed"] is False
        pong = peer.of("pong")[0]
        assert pong["t0"] == 123.0 and abs(pong["t1"] - time.time() * 1000) < 5000

        # The bot opens with the notice: heard as audio, seen as video, logged as a transcript line.
        await peer.until(lambda: any(m["kind"] == "disclosure" for m in peer.of("transcript")))
        assert peer.of("transcript")[0]["text"] == disclosure.opening(cfg)
        assert peer.loud_audio_frames > 10 and peer.video_frames > 10 and peer.video_size == (64, 64)
        assert "speaking" in [m["state"] for m in peer.of("state")]

        # A participant speaks; the bot answers; timings arrive.
        peer.mic.say(np.concatenate([speech_like(1.0), np.zeros(IN_RATE, dtype=np.int16)]))
        await peer.until(lambda: any(m["text"] == "It is going well." for m in peer.of("transcript")))
        assert any(m["role"] == "participant" and m["text"] == "How is the project going?" for m in peer.of("transcript"))
        eos, metrics = peer.of("turn_eos")[-1], peer.of("metrics")[-1]
        assert eos["turn"] == metrics["turn"] and abs(eos["t"] - time.time() * 1000) < 30_000
        assert 500 <= metrics["stages"]["vad_wait"] <= 900  # real time this time
        assert metrics["eos_to_audio_ms"] < 4000
        peer.send(type="client_latency", turn=metrics["turn"], ms=1234.5)

        # Controls.
        peer.send(type="mute", on=True)
        await peer.until(lambda: peer.of("state")[-1]["muted"] is True)
        peer.send(type="mute", on=False)
        peer.send(type="inject_text", text="Are you a real person?")
        await peer.until(lambda: peer.of("transcript")[-1]["text"] == disclosure.on_request(cfg))
        await peer.until(lambda: orch.session.turn_metrics[0].client_ms == 1234.5)
        status = await (await http.get("/api/status")).json()
        assert status["connected"] is True and status["session"]["latency_client"]["count"] == 1

        # Hang up: the call is wrapped up and saved.
        peer.send(type="stop")
        await peer.until(lambda: orch.last_call is not None)
        await peer.until(lambda: peer.of("state")[-1]["state"] == "ended")  # the message may still be in flight
        assert orch.last_call.errors == [] and (orch.last_call.folder / "summary.md").is_file()
        assert "How is the project going?" in (orch.last_call.folder / "transcript.md").read_text(encoding="utf-8")
    finally:
        await peer.close()


async def test_reconnect_continues_the_same_call(server):
    orch, http = server
    first = Peer(http)
    await first.connect()
    first.send(type="start")
    await first.until(lambda: first.of("session"))
    call_id = first.of("session")[0]["id"]
    await first.until(lambda: orch.session._disclosed)
    await first.close()  # the link drops

    second = Peer(http)
    try:
        await second.connect()
        second.send(type="start")
        await second.until(lambda: second.of("session"))
        assert second.of("session")[0] == {"type": "session", "id": call_id, "resumed": True}
        assert orch.session.id == call_id and orch.session.state != "ended"
        # No second opening notice on a reconnect.
        second.send(type="inject_text", text="Still there?")
        await second.until(lambda: any(m["text"] == "It is going well." for m in second.of("transcript")))
        assert sum(l.kind == "disclosure" for l in orch.session.transcript.lines) == 1
    finally:
        await second.close()
