"""HTTP + WebRTC front of the orchestrator. See docs/protocol.md."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from aiohttp import web
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from ..audio import FRAME_SAMPLES
from ..config import Config
from ..engines import build_engines
from ..engines.base import Engines
from ..pipeline.session import CallSession
from ..postcall import CallResult, finish_call
from ..tools.base import ToolRegistry
from ..tools.knowledge_tools import knowledge_tools
from ..tools.web_search import WebSearchTool
from . import ice
from .webrtc import BotAudioTrack, BotVideoTrack, read_call_audio

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
_SILENCE = np.zeros(FRAME_SAMPLES, dtype=np.int16)
ORCH = web.AppKey("orchestrator", object)


class Orchestrator:
    """Holds the one call the bot can be on, and whichever client is connected to it."""

    def __init__(self, cfg: Config, engines: Engines | None = None,
                 tools: ToolRegistry | None = None, index: Any | None = None):
        self.cfg = cfg
        self.engines = engines or build_engines(cfg)
        self.index = index
        if tools is None:
            if index is None and cfg.knowledge.enabled:
                from ..knowledge import open_index

                self.index = open_index(cfg)
            found: list[Any] = []
            if cfg.web_search.enabled:
                found.append(WebSearchTool(cfg.web_search))
            if self.index is not None:
                found.extend(knowledge_tools(self.index, cfg.knowledge))
            tools = ToolRegistry(found)
        self.tools = tools
        self.session: CallSession | None = None
        self.last_call: CallResult | None = None
        self.last_sync: dict[str, Any] | None = None
        self._pc: RTCPeerConnection | None = None
        self._channel: Any = None
        self._grace: asyncio.Task | None = None
        self._background: set[asyncio.Task] = set()
        self._sync_lock = asyncio.Lock()
        self._pc_mirror: Any = None
        self._dark = np.zeros((self.engines.avatar.height, self.engines.avatar.width, 3), dtype=np.uint8)

    # ------------------------------------------------------------------ media sources

    def _live(self) -> CallSession | None:
        s = self.session
        return s if s is not None and s.state != "ended" else None

    def _pull_audio(self) -> np.ndarray:
        s = self._live()
        return s.playout.pull_audio() if s else _SILENCE

    def _frame(self) -> np.ndarray:
        s = self._live()
        return s.playout.current_frame() if s else self._dark

    def _feed(self, pcm: np.ndarray) -> None:
        s = self._live()
        if s:
            s.feed_audio(pcm)

    # ------------------------------------------------------------------ signalling

    async def offer(self, sdp: str, kind: str, local: bool = False) -> dict[str, Any]:
        await self._close_peer()
        if self._grace:
            self._grace.cancel()
            self._grace = None
        pc = RTCPeerConnection(RTCConfiguration(iceServers=ice.ice_servers(self.cfg)))
        self._pc = pc
        pc.addTrack(BotAudioTrack(self._pull_audio))
        pc.addTrack(BotVideoTrack(self._frame))

        @pc.on("track")
        def on_track(track: Any) -> None:
            if track.kind == "audio":
                self._spawn(read_call_audio(track, self._feed))

        @pc.on("datachannel")
        def on_channel(channel: Any) -> None:
            if channel.label != "control":
                return
            self._channel = channel
            channel.on("message", lambda raw: self._on_message(pc, raw))
            if self._live():
                self.session.attach(self._send)

        @pc.on("connectionstatechange")
        async def on_state() -> None:
            log.info("peer connection %s", pc.connectionState)
            if pc.connectionState in ("failed", "closed") and self._pc is pc:
                self._pc, self._channel = None, None
                if self._live():
                    self.session.attach(None)
                    self._grace = asyncio.create_task(self._hang_up_after_grace())

        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=kind))
        await pc.setLocalDescription(await pc.createAnswer())
        answer = pc.localDescription.sdp
        # A peer on this machine (deploy/standin bench inside the container) reaches us directly;
        # everyone else comes through Caddy and must be pointed at the public address.
        if self.cfg.network.public_ip and not local:
            answer = ice.advertise_public_ip(answer, self.cfg.network.public_ip)
        return {"sdp": answer, "type": pc.localDescription.type, "ice_servers": ice.ice_servers_json(self.cfg)}

    async def _close_peer(self) -> None:
        pc, self._pc, self._channel = self._pc, None, None
        if pc is not None:
            await pc.close()

    async def _hang_up_after_grace(self) -> None:
        await asyncio.sleep(self.cfg.server.reconnect_grace_s)
        log.warning("client did not reconnect within %.0f s; ending the call", self.cfg.server.reconnect_grace_s)
        await self.end_call()

    # ------------------------------------------------------------------ control channel

    def _send(self, event: dict[str, Any]) -> None:
        ch = self._channel
        if ch is not None and ch.readyState == "open":
            ch.send(json.dumps(event))

    def _on_message(self, pc: RTCPeerConnection, raw: Any) -> None:
        if pc is not self._pc or not isinstance(raw, str):
            return
        try:
            msg = json.loads(raw)
            kind = msg.get("type") if isinstance(msg, dict) else None
        except ValueError:
            return
        s = self._live()
        if kind == "ping":
            self._send({"type": "pong", "t0": msg.get("t0"), "t1": round(time.time() * 1000, 1)})
        elif kind == "start":
            self._spawn(self.start_call(test=msg.get("test") is True))
        elif kind == "stop":
            self._spawn(self.end_call())
        elif s is None:
            return
        elif kind == "mute":
            s.set_muted(bool(msg.get("on")))
        elif kind == "takeover":
            s.set_takeover(bool(msg.get("on")))
        elif kind == "redisclose":
            s.redisclose()
        elif kind == "inject_text":
            s.inject_text(str(msg.get("text", "")))
        elif kind == "client_latency":
            try:
                s.client_latency(int(msg["turn"]), float(msg["ms"]))
            except (KeyError, TypeError, ValueError):
                pass

    async def start_call(self, test: bool = False) -> None:
        s = self._live()
        if s is not None:
            s.attach(self._send)
            self._send({"type": "session", "id": s.id, "resumed": True})
            return
        s = CallSession(self.cfg, self.engines, self.tools, emit=self._send)
        s.test = test
        self.session = s
        log.info("call %s started%s", s.id, " (test call: no delivery, not added to memory)" if test else "")
        self._send({"type": "session", "id": s.id, "resumed": False})
        await s.start()

    async def end_call(self) -> None:
        s = self._live()
        if s is None:
            return
        if self._grace and self._grace is not asyncio.current_task():
            self._grace.cancel()
        self._grace = None
        await s.stop()
        log.info("call %s ended", s.id)
        self.last_call = await finish_call(s, self.cfg, self.engines.llm, self.index)
        log.info("call %s wrapped up: saved=%s delivered=%s errors=%s", s.id,
                 self.last_call.folder, self.last_call.delivered, self.last_call.errors)

    # ------------------------------------------------------------------ knowledge

    async def sync_knowledge(self) -> dict[str, Any]:
        if self.index is None:
            return {"error": "knowledge is disabled"}
        if self._sync_lock.locked():
            return {"error": "a sync is already running"}
        async with self._sync_lock:
            from ..knowledge import KnowledgeSync

            report = await asyncio.to_thread(KnowledgeSync(self.cfg, self.index).run)
            self.last_sync = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **report.to_dict()}
            return self.last_sync

    # PC folders pushed by the client (docs/protocol.md section 3)
    def _mirror(self) -> Any:
        from ..knowledge.pc_push import PcMirror, PushError

        if self.index is None:
            raise PushError(409, "knowledge is disabled")
        if self.cfg.knowledge.pc_agent.url:
            raise PushError(409, "the server pulls from knowledge.pc_agent.url; push is off")
        if self._pc_mirror is None:
            self._pc_mirror = PcMirror(self.cfg)
        return self._pc_mirror

    async def pc_manifest(self, data: Any) -> dict[str, Any]:
        async with self._sync_lock:
            mirror = self._mirror()
            return await asyncio.to_thread(mirror.receive_manifest, data)

    async def pc_file(self, root: str, rel: str, body: bytes, mtime: float | None) -> None:
        async with self._sync_lock:
            mirror = self._mirror()
            await asyncio.to_thread(mirror.receive_file, root, rel, body, mtime)

    async def pc_commit(self) -> dict[str, Any]:
        async with self._sync_lock:
            mirror = self._mirror()
            report = await asyncio.to_thread(mirror.commit, self.index)
            out = report.to_dict()
            out["skipped"] = out["skipped_secret"] + out["skipped_other"]
            log.info("pc push committed: %s", json.dumps({k: out[k] for k in ("added", "updated", "removed", "unchanged")}))
            return out

    async def _sync_loop(self) -> None:
        minutes = self.cfg.knowledge.sync_interval_minutes
        while True:
            await asyncio.sleep(minutes * 60)
            if self._live():
                continue  # never compete with a call for the machine
            try:
                await self.sync_knowledge()
            except Exception:
                log.exception("scheduled knowledge sync failed")

    # ------------------------------------------------------------------ lifecycle

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task) -> None:
        self._background.discard(task)
        if not task.cancelled() and task.exception():
            log.error("background task failed", exc_info=task.exception())

    async def startup(self) -> None:
        n = self.cfg.network
        if n.port_min:
            ice.pin_udp_ports(n.port_min, n.port_max)
            log.info("WebRTC UDP ports pinned to %d-%d%s", n.port_min, n.port_max,
                     f", advertised on {n.public_ip}" if n.public_ip else "")
        if self.index is not None and self.cfg.knowledge.sync_interval_minutes > 0:
            self._spawn(self._sync_loop())

    async def shutdown(self) -> None:
        await self.end_call()
        for task in list(self._background):
            task.cancel()
        await self._close_peer()

    def status(self) -> dict[str, Any]:
        e = self.cfg.engines
        out: dict[str, Any] = {
            "session": self.session.status() if self.session else None,
            "connected": self._pc is not None and self._pc.connectionState == "connected",
            "engines": {"vad": e.vad, "stt": e.stt, "llm": e.llm, "tts": e.tts, "avatar": e.avatar},
            "tools": self.tools.names(),
            "last_sync": self.last_sync,
        }
        ready = getattr(self.engines.avatar, "ready", None)
        if ready is not None:
            out["avatar_ready"] = bool(ready)
        if self.index is not None:
            out["knowledge"] = self.index.stats()
        if self.last_call:
            out["last_call"] = {"id": self.last_call.call_id, "delivered": self.last_call.delivered,
                                "folder": str(self.last_call.folder) if self.last_call.folder else None,
                                "errors": self.last_call.errors}
        return out


def create_app(orch: Orchestrator) -> web.Application:
    token = orch.cfg.secrets.api_token

    @web.middleware
    async def require_token(request: web.Request, handler: Any) -> web.StreamResponse:
        # Every /api/* request needs the token, in the Authorization header only (never a URL,
        # which would end up in logs). Without a configured token this is a local dev server:
        # __main__ refuses to bind anything but loopback in that case.
        if token and request.path.startswith("/api/"):
            given = request.headers.get("Authorization", "")
            if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
                return web.json_response({"error": "missing or wrong API token"}, status=401)
        return await handler(request)

    max_body = int(orch.cfg.knowledge.max_file_mb * 1024 * 1024) + (1 << 20)
    app = web.Application(middlewares=[require_token], client_max_size=max(max_body, 16 << 20))
    app[ORCH] = orch

    async def healthz(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def status(_: web.Request) -> web.Response:
        return web.json_response(orch.status())

    async def offer(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            sdp, kind = body["sdp"], body["type"]
        except (ValueError, KeyError, TypeError):
            return web.json_response({"error": "expected JSON with sdp and type"}, status=400)
        if kind != "offer" or not isinstance(sdp, str):
            return web.json_response({"error": "type must be 'offer'"}, status=400)
        try:
            local = request.remote in ("127.0.0.1", "::1")
            return web.json_response(await orch.offer(sdp, kind, local=local))
        except Exception as exc:
            log.exception("could not answer the offer")
            return web.json_response({"error": f"bad offer: {type(exc).__name__}"}, status=400)

    async def sync(_: web.Request) -> web.Response:
        report = await orch.sync_knowledge()
        return web.json_response(report, status=409 if "error" in report else 200)

    async def pc_call(fn: Any) -> web.Response:
        from ..knowledge.pc_push import PushError

        try:
            return web.json_response(await fn())
        except PushError as exc:
            return web.json_response({"error": str(exc)}, status=exc.status)

    async def pc_manifest(request: web.Request) -> web.Response:
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "expected JSON"}, status=400)
        return await pc_call(lambda: orch.pc_manifest(data))

    async def pc_file(request: web.Request) -> web.Response:
        root, rel = request.query.get("root", ""), request.query.get("path", "")
        try:
            mtime = float(request.headers["X-Mtime"]) if "X-Mtime" in request.headers else None
        except ValueError:
            return web.json_response({"error": "bad X-Mtime"}, status=400)
        if request.content_length is not None and request.content_length > orch.cfg.knowledge.max_file_mb * 1024 * 1024:
            return web.json_response({"error": "file too large"}, status=413)
        body = await request.read()

        async def go() -> dict[str, Any]:
            await orch.pc_file(root, rel, body, mtime)
            return {"ok": True}
        return await pc_call(go)

    async def pc_commit(_: web.Request) -> web.Response:
        return await pc_call(orch.pc_commit)

    async def index_page(_: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "index.html")

    app.router.add_get("/healthz", healthz)
    app.router.add_get("/api/status", status)
    app.router.add_post("/api/offer", offer)
    app.router.add_post("/api/knowledge/sync", sync)
    app.router.add_post("/api/pc/manifest", pc_manifest)
    app.router.add_put("/api/pc/file", pc_file)
    app.router.add_post("/api/pc/commit", pc_commit)
    app.router.add_get("/", index_page)

    async def on_startup(_: web.Application) -> None:
        await orch.startup()

    async def on_cleanup(_: web.Application) -> None:
        await orch.shutdown()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app
