from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

import numpy as np
import pytest

from standin.audio import IN_RATE
from standin.config import BlockedTopic, Config
from standin.engines.base import Engines
from standin.engines.fake import DrawnAvatar, EnergyVAD, ScriptedLLM, ScriptedSTT, ToneTTS, speech_like
from standin.pipeline.session import CallSession
from standin.tools.base import ToolRegistry


@pytest.fixture
def cfg(tmp_path) -> Config:
    c = Config()
    c.base_dir = tmp_path
    c.config_dir = tmp_path / "config"
    c.owner.name = "Vlad"
    c.bot.name = "Vlad's assistant"
    c.bot.opening_line = "Hi all."
    c.bot.blocked_topics = [BlockedTopic("salary", ["salary", "pay rise"])]
    c.lookup.first_filler_s = 0.05
    c.lookup.second_filler_s = 0.15
    c.lookup.give_up_s = 0.4
    c.knowledge.enabled = False
    c.web_search.enabled = False
    return c


class Harness:
    """Drives a CallSession by hand: feeds audio in, pulls audio out."""

    def __init__(self, cfg: Config, llm: Any = None, stt: Any = None, tts: Any = None, tools: list | None = None,
                 avatar: Any = None):
        self.cfg = cfg
        self.events: list[dict] = []
        self.llm = llm or ScriptedLLM()
        self.stt = stt or ScriptedSTT(["How is the project going?"])
        self.tts = tts or ToneTTS()
        self.engines = Engines(EnergyVAD(), self.stt, self.llm, self.tts, avatar or DrawnAvatar(size=32))
        self.session = CallSession(cfg, self.engines, ToolRegistry(tools or []), emit=self.events.append)

    async def play(self, ms: int) -> np.ndarray:
        """Play ``ms`` of output as fast as possible; returns what was sent (48 kHz)."""
        out = []
        for _ in range(ms // 20):
            out.append(self.session.playout.pull_audio())
            await asyncio.sleep(0)
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int16)

    async def until(self, cond: Callable[[], bool], timeout: float = 5.0, pump: bool = True) -> None:
        end = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > end:
                raise AssertionError("condition not reached in time")
            if pump:
                self.session.playout.pull_audio()
            await asyncio.sleep(0)

    async def idle(self) -> None:
        """Wait until the bot has finished whatever it was saying."""
        s = self.session
        await self.until(lambda: not s._active and s._turn_q.empty() and s._speech_q.empty()
                         and (s._reply_task is None or s._reply_task.done()))

    def feed(self, pcm: np.ndarray, chunk: int = 320) -> None:
        for i in range(0, len(pcm), chunk):
            self.session.feed_audio(pcm[i:i + chunk])

    def say(self, seconds: float = 1.0, seed: int = 1) -> None:
        """A participant utterance followed by enough silence to end the turn."""
        self.feed(speech_like(seconds, seed))
        self.feed(np.zeros(int(0.8 * IN_RATE), dtype=np.int16))

    async def open(self) -> None:
        await self.session.start()
        await self.until(lambda: self.session._disclosed)
        await self.idle()

    def bot_lines(self) -> list[str]:
        return [l.text for l in self.session.transcript.lines if l.role == "bot"]

    def types(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]


@pytest.fixture
async def harness(cfg):
    made: list[Harness] = []

    def make(**kw) -> Harness:
        h = Harness(cfg, **kw)
        made.append(h)
        return h

    yield make
    for h in made:
        await h.session.stop()


@pytest.fixture(autouse=True)
def _loopback_ice_only(monkeypatch):
    """WebRTC tests talk to themselves: gather ICE candidates on loopback only. On a
    developer PC every adapter (VPN, Hyper-V, Wi-Fi) would otherwise get a socket,
    which is slow and, with some VPN adapters, leaves Windows unable to close the loop."""
    import aioice.ice

    monkeypatch.setattr(aioice.ice, "get_host_addresses", lambda use_ipv4, use_ipv6: ["127.0.0.1"])
