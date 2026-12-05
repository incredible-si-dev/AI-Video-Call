"""WebRTC peer, control data channel and reconnect-with-backoff (docs/protocol.md section 1)."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

import aiohttp
from aiortc import (
    MediaStreamTrack,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError

from . import ice, protocol
from .api import AuthRejected, ServerAccess
from .state import ClientState

log = logging.getLogger(__name__)

BACKOFF_SCHEDULE = (1.0, 2.0, 4.0, 8.0, 15.0)  # seconds; the last value is the cap
PING_INTERVAL_S = 3.0
AUTH_BACKOFF_S = 60.0  # after a 401: the token is wrong, so retry only rarely


class Backoff:
    """1, 2, 4, 8, then 15 s forever; ``reset()`` after a successful connection."""

    def __init__(self, schedule: tuple[float, ...] = BACKOFF_SCHEDULE) -> None:
        self._schedule = schedule
        self._attempt = 0

    def next_delay(self) -> float:
        delay = self._schedule[min(self._attempt, len(self._schedule) - 1)]
        self._attempt += 1
        return delay

    def reset(self) -> None:
        self._attempt = 0


def should_resend_start(start_requested: bool, session_ended: bool) -> bool:
    """After a (re)connect: re-attach to the call if the bot was started and has not been stopped/ended."""
    return start_requested and not session_ended


class Connection:
    def __init__(
        self,
        server: "str | ServerAccess",
        state: ClientState,
        *,
        ice_servers: Optional[list[RTCIceServer]] = None,
        auth_backoff: float = AUTH_BACKOFF_S,
        audio_track: Optional[MediaStreamTrack] = None,
        on_audio: Optional[Callable[[Any], None]] = None,
        on_video: Optional[Callable[[Any], None]] = None,
        on_message: Optional[Callable[[dict], None]] = None,
        client: str = "windows",
        ping_interval: float = PING_INTERVAL_S,
        connect_timeout: float = 20.0,
    ) -> None:
        self._access = server if isinstance(server, ServerAccess) else ServerAccess(server)
        self._url = self._access.url("/api/offer")
        self._local_ice = list(ice_servers or [])
        self._server_ice: list[RTCIceServer] = []  # from the last answer; used on the next reconnect
        self._auth_backoff = auth_backoff
        self.state = state
        self._audio_track = audio_track
        self._on_audio = on_audio
        self._on_video = on_video
        self._on_message = on_message
        self._client = client
        self._ping_interval = ping_interval
        self._connect_timeout = connect_timeout
        self.clock = protocol.ClockSync()
        self.backoff = Backoff()
        self._pc: Optional[RTCPeerConnection] = None
        self._channel: Any = None
        self._down = asyncio.Event()
        self._closed = False
        self._start_requested = False
        self._session_ended = False
        self._tasks: set[asyncio.Task] = set()

    # --- public API --------------------------------------------------------------------------

    @property
    def is_open(self) -> bool:
        return self._channel is not None and self._channel.readyState == "open"

    def send(self, msg: dict) -> bool:
        if not self.is_open:
            return False
        try:
            self._channel.send(protocol.dumps(msg))
            return True
        except Exception:
            log.exception("control send failed")
            return False

    def start_bot(self) -> None:
        self._start_requested = True
        self._session_ended = False
        self.send(protocol.start())

    def stop_bot(self) -> None:
        self._start_requested = False
        self.send(protocol.stop())

    def ice_servers(self) -> list[RTCIceServer]:
        """What the next peer connection will use: local TURN settings plus the server's last list."""
        return ice.merge_ice_servers(self._local_ice, self._server_ice)

    async def run(self) -> None:
        """Connect, and reconnect with backoff until ``close()``."""
        while not self._closed:
            auth_failed = False
            try:
                await self._connect_once()
                self.backoff.reset()
                self.state.set_connection("connected")
                self.state.update(error="")
                await self._down.wait()
            except asyncio.CancelledError:
                raise
            except AuthRejected as exc:
                log.error("%s", exc)
                self.state.update(error=str(exc))
                auth_failed = True
            except Exception as exc:
                log.warning("connection attempt failed: %s", exc)
                self.state.update(error=f"connection: {exc}")
            await self._teardown()
            if self._closed:
                break
            self.state.set_connection("reconnecting")
            delay = self._auth_backoff if auth_failed else self.backoff.next_delay()
            log.info("reconnecting in %.0f s", delay)
            await asyncio.sleep(delay)
        self.state.set_connection("disconnected")

    async def close(self) -> None:
        self._closed = True
        self._down.set()
        await self._teardown()
        self.state.set_connection("disconnected")

    # --- internals ---------------------------------------------------------------------------

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _teardown(self) -> None:
        pc, self._pc, self._channel = self._pc, None, None
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        if pc is not None:
            try:
                await pc.close()
            except Exception:
                pass

    async def _connect_once(self) -> None:
        await self._teardown()
        self._down = asyncio.Event()
        is_reconnect = self._start_requested
        pc = RTCPeerConnection(ice.build_configuration(self._local_ice, self._server_ice))
        self._pc = pc

        if self._audio_track is not None:
            pc.addTrack(self._audio_track)
        else:
            pc.addTransceiver("audio", direction="sendrecv")
        pc.addTransceiver("video", direction="recvonly")
        channel = pc.createDataChannel("control", ordered=True)
        self._channel = channel
        opened = asyncio.Event()

        @channel.on("open")
        def _on_open() -> None:
            opened.set()
            self._spawn(self._ping_loop())
            if should_resend_start(self._start_requested, self._session_ended):
                self.send(protocol.start())
                snap = self.state.snapshot()
                if is_reconnect and snap["muted"]:
                    self.send(protocol.mute(True))
                if is_reconnect and snap["takeover"]:
                    self.send(protocol.takeover(True))

        @channel.on("message")
        def _on_channel_message(raw: Any) -> None:
            self._handle_raw(raw)

        @pc.on("connectionstatechange")
        def _on_state() -> None:
            log.info("peer connection state: %s", pc.connectionState)
            if pc.connectionState in ("failed", "disconnected", "closed"):
                self._down.set()

        @pc.on("track")
        def _on_track(track: MediaStreamTrack) -> None:
            if track.kind == "audio":
                self._spawn(self._consume(track, self._on_audio))
            elif track.kind == "video":
                self._spawn(self._consume(track, self._on_video))

        await pc.setLocalDescription(await pc.createOffer())
        payload = {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "client": self._client,
        }
        timeout = aiohttp.ClientTimeout(total=self._connect_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            async with http.post(self._url, json=payload, **self._access.request_kwargs()) as resp:
                self._access.raise_for_auth(resp.status)
                if resp.status != 200:
                    raise RuntimeError(f"/api/offer returned HTTP {resp.status}")
                answer = await resp.json()
        self._server_ice = ice.parse_server_ice(answer.get("ice_servers"))
        await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
        await asyncio.wait_for(opened.wait(), self._connect_timeout)

    def _handle_raw(self, raw: Any) -> None:
        msg = protocol.parse_message(raw)
        if msg is None:
            return
        kind = msg["type"]
        if kind == "pong":
            try:
                self.clock.add_sample(float(msg["t0"]), float(msg["t1"]), protocol.now_ms())
            except (KeyError, TypeError, ValueError):
                pass
        elif kind == "state" and msg.get("state") == "ended":
            self._session_ended = True
        elif kind == "session":
            self._session_ended = False
        if self._on_message is not None:
            try:
                self._on_message(msg)
            except Exception:
                log.exception("message handler failed")

    async def _ping_loop(self) -> None:
        while True:
            self.send(protocol.ping(protocol.now_ms()))
            await asyncio.sleep(self._ping_interval)

    async def _consume(self, track: MediaStreamTrack, sink: Optional[Callable[[Any], None]]) -> None:
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            if sink is not None:
                try:
                    sink(frame)
                except Exception:
                    log.exception("media sink failed")
