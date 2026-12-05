"""Wires everything together. asyncio runs on a background thread, tkinter on the main thread."""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Callable, Optional

from . import protocol
from .audio_capture import LoopbackAudioTrack, LoopbackCapture
from .api import ServerAccess
from .audio_out import AudioOut
from .config import ClientConfig
from .connection import Connection
from .fileagent import FileAgent, FileAgentError
from .hotkeys import HotkeyManager
from .ice import local_ice_servers, restrict_ice_interfaces
from .pcsync import PcSync
from .settings import Settings
from .state import ClientState
from .takeover import Takeover
from .video_out import VideoOut

log = logging.getLogger(__name__)


class Controls:
    """Owner actions. Not thread-safe by itself: call them on the event-loop thread (``App.call``)."""

    def __init__(self, state: ClientState, connection: Any, audio_out: Any, takeover: Any) -> None:
        self._state = state
        self._conn = connection
        self._audio_out = audio_out
        self._takeover = takeover

    def start_bot(self) -> None:
        self._state.update(bot_started=True)
        self._conn.start_bot()

    def stop_bot(self) -> None:
        self._state.update(bot_started=False)
        self._conn.stop_bot()

    def set_muted(self, on: bool) -> None:
        self._audio_out.set_muted(on)          # local gate first: instant silence
        self._state.update(muted=on)
        self._conn.send(protocol.mute(on))     # then tell the server

    def toggle_mute(self) -> bool:
        on = not self._state["muted"]
        self.set_muted(on)
        return on

    def toggle_takeover(self) -> bool:
        return self._takeover.toggle()

    def redisclose(self) -> None:
        self._conn.send(protocol.redisclose())


class App:
    def __init__(self, config: ClientConfig, settings: Settings, ui: bool = True) -> None:
        self.config = config
        self.settings = settings
        self.use_ui = ui
        self.state = ClientState()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop: Optional[asyncio.Event] = None
        self._ready = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.controls: Optional[Controls] = None
        self.pc_sync: Optional[PcSync] = None

    # --- thread-safe entry points (UI / hotkey threads) --------------------------------------

    def call(self, fn: Callable[[], Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def run() -> None:
            try:
                fn()
            except Exception:
                log.exception("action failed")
                self.state.update(error="action failed, see log")

        loop.call_soon_threadsafe(run)

    def start_bot(self) -> None:
        self.call(lambda: self.controls.start_bot())

    def stop_bot(self) -> None:
        self.call(lambda: self.controls.stop_bot())

    def toggle_mute(self) -> None:
        self.call(lambda: self.controls.toggle_mute())

    def toggle_takeover(self) -> None:
        self.call(lambda: self.controls.toggle_takeover())

    def redisclose(self) -> None:
        self.call(lambda: self.controls.redisclose())

    def sync_pc_now(self) -> None:
        self.call(lambda: self.pc_sync.request_now() if self.pc_sync is not None else None)

    def shutdown(self) -> None:
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(stop.set)

    # --- lifecycle ---------------------------------------------------------------------------

    def run(self) -> None:
        self._thread = threading.Thread(target=self._thread_main, name="asyncio", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10)
        try:
            if self.use_ui:
                from .ui import StatusWindow  # lazy: tkinter

                window = StatusWindow(self.state, self, on_close=self.shutdown)
                window.run()
            else:
                while self._thread.is_alive():
                    self._thread.join(timeout=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()
            self._thread.join(timeout=10)

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._main())
        except Exception:
            log.exception("client crashed")
            self.state.update(error="client crashed, see log")
        finally:
            self._ready.set()
            self._close_loop(loop)

    @staticmethod
    def _close_loop(loop: asyncio.AbstractEventLoop, timeout: float = 5.0) -> None:
        """The peer connections are already closed by ``_main``. On Windows the proactor loop can hang in
        ``close()`` on leftover UDP sockets, so close it on a helper thread and give up after ``timeout``."""
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.wait(pending, timeout=timeout))
        except Exception:
            log.exception("cancelling leftover tasks")
        closer = threading.Thread(target=loop.close, name="loop-close", daemon=True)
        closer.start()
        closer.join(timeout)
        if closer.is_alive():
            log.warning("event loop did not close within %.0f s; exiting anyway", timeout)

    def _try(self, label: str, fn: Callable[[], Any]) -> bool:
        """Start an optional hardware component; a failure is shown in the UI, not fatal."""
        try:
            fn()
            return True
        except Exception as exc:
            log.exception("%s failed", label)
            self.state.update(error=f"{label}: {exc}")
            return False

    async def _main(self) -> None:
        cfg = self.config
        loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        state = self.state
        state.update(server=self.settings.server_host)
        access = ServerAccess.from_settings(self.settings)
        try:
            restrict_ice_interfaces(self.settings.ice_interfaces, self.settings.server_host)
        except OSError as exc:
            state.update(error=f"STANDIN_ICE_INTERFACES=auto: {exc}")

        video_out = VideoOut(cfg.video.width, cfg.video.height, cfg.video.fps)
        audio_out = AudioOut(cfg.audio.output_device, cfg.audio.jitter_target_ms, cfg.audio.jitter_max_ms)
        track = LoopbackAudioTrack()
        capture = LoopbackCapture(cfg.audio.capture_device, loop, track)

        def on_message(msg: dict) -> None:
            state.apply_server_message(msg)
            if msg["type"] == "turn_eos":
                try:
                    meter.on_turn_eos(int(msg["turn"]), float(msg["t"]))
                except (KeyError, TypeError, ValueError):
                    pass

        def on_video(frame: Any) -> None:
            if video_out.accepting_bot:
                video_out.push_bot_frame(frame.to_ndarray(format="rgb24"))

        conn = Connection(
            access, state, audio_track=track, on_audio=audio_out.push, on_video=on_video,
            on_message=on_message, ice_servers=local_ice_servers(self.settings),
        )

        def on_report(report: protocol.LatencyReport) -> None:
            state.add_latency(report.ms)
            conn.send(protocol.client_latency(report.turn, report.ms))

        meter = protocol.LatencyMeter(conn.clock, on_report)
        audio_out.on_frame = meter.feed
        state.subscribe(
            lambda changed: video_out.set_connected(changed["connection"] == "connected")
            if "connection" in changed else None
        )

        takeover = Takeover(cfg.takeover, audio_out, video_out, state, conn.send)
        self.controls = Controls(state, conn, audio_out, takeover)

        self._try("virtual camera", video_out.start)
        self._try("audio output", audio_out.start)
        self._try("loopback capture", capture.start)

        hotkeys: Optional[HotkeyManager] = None

        def start_hotkeys() -> None:
            nonlocal hotkeys
            hotkeys = HotkeyManager({
                cfg.hotkeys.mute: self.toggle_mute,
                cfg.hotkeys.takeover: self.toggle_takeover,
                cfg.hotkeys.redisclose: self.redisclose,
            })
            hotkeys.start()

        self._try("hotkeys", start_hotkeys)

        agent: Optional[FileAgent] = None
        if cfg.file_agent.enabled:
            try:
                agent = FileAgent(cfg.file_agent, self.settings.agent_token or None)
                await agent.start()
            except (FileAgentError, OSError) as exc:
                log.error("file agent not started: %s", exc)
                state.update(error=f"file agent: {exc}")
                agent = None

        conn_task = asyncio.ensure_future(conn.run())
        self.pc_sync = PcSync(access, cfg.pc_sync, state)
        sync_task = asyncio.ensure_future(self.pc_sync.run())  # background task; never blocks the call media
        self._ready.set()
        try:
            await self._stop.wait()
        finally:
            if hotkeys is not None:
                hotkeys.stop()
            takeover.shutdown()
            await conn.close()
            conn_task.cancel()
            sync_task.cancel()
            await asyncio.gather(conn_task, sync_task, return_exceptions=True)
            for label, fn in (("loopback capture", capture.stop), ("audio output", audio_out.stop),
                              ("virtual camera", video_out.stop)):
                try:
                    fn()
                except Exception:
                    log.exception("stopping %s", label)
            if agent is not None:
                await agent.stop()
