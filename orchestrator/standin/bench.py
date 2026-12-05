"""Latency benchmark: plays the part of a call participant over real WebRTC.

It connects to a running orchestrator exactly as the Windows client does, waits
for the opening notice, then asks each question as audio and measures what a
participant would experience. Per turn it records:

* ``client_ms``: end of the question's speech to the first audible bot audio,
  measured at this peer, using the ping/pong clock offset (the SOW's figure; it
  includes the VAD silence wait and network both ways);
* the server's own stage timings (``metrics`` messages);
* what was heard (the participant transcript line) and what the bot said.

It also counts the video frames received, to check the avatar keeps 25 fps.

Questions come from a text file (one per line, spoken by the TTS container)
or from a folder of WAV files (mono 16-bit, any rate).

On the GPU server, run inside the orchestrator container, for example:

    deploy/standin bench --questions /app/config/bench_questions.txt

which runs ``python -m standin.bench --url http://127.0.0.1:8080 --tts-url http://tts:9002 ...``.
"""
from __future__ import annotations

import argparse
import asyncio
import fractions
import json
import logging
import os
import sys
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame

from .audio import IN_RATE, resample
from .pipeline.records import latency_stats

log = logging.getLogger("standin.bench")

LOUD = 500  # int16 peak that counts as audible bot audio
QUIET_DONE_S = 1.2  # this long without bot audio (and not speaking) = the bot has finished


@dataclass
class Question:
    label: str
    pcm16k: np.ndarray
    text: str = ""


@dataclass
class TurnResult:
    label: str
    question: str
    heard: str = ""
    reply: str = ""
    turn: int | None = None
    client_ms: float | None = None
    server_eos_to_audio_ms: float | None = None
    stages: dict[str, float] = field(default_factory=dict)
    error: str = ""


@dataclass
class Report:
    url: str
    started: str
    turns: list[TurnResult]
    target_ms: float
    video_fps: float | None = None
    opening_ms: float | None = None

    def summary(self) -> dict[str, Any]:
        ok = [t for t in self.turns if t.client_ms is not None]
        stage_names = sorted({k for t in ok for k in t.stages})
        return {
            "turns": len(self.turns),
            "answered": len(ok),
            "failed": [t.label for t in self.turns if t.error],
            "client": latency_stats([t.client_ms for t in ok]),
            "server_eos_to_audio": latency_stats([t.server_eos_to_audio_ms for t in ok
                                                  if t.server_eos_to_audio_ms is not None]),
            "stages": {n: latency_stats([t.stages[n] for t in ok if n in t.stages]) for n in stage_names},
            "within_target": sum(1 for t in ok if t.client_ms <= self.target_ms),
            "target_ms": self.target_ms,
            "video_fps": self.video_fps,
        }

    def to_json(self) -> dict[str, Any]:
        return {"url": self.url, "started": self.started, "opening_ms": self.opening_ms,
                "summary": self.summary(), "turns": [asdict(t) for t in self.turns]}

    def render_text(self) -> str:
        s = self.summary()
        lines = [f"Benchmark against {self.url} ({self.started})", ""]
        lines.append(f"{'#':>2}  {'client ms':>9}  {'server ms':>9}  question -> reply")
        for i, t in enumerate(self.turns, 1):
            c = f"{t.client_ms:9.0f}" if t.client_ms is not None else f"{'-':>9}"
            sv = f"{t.server_eos_to_audio_ms:9.0f}" if t.server_eos_to_audio_ms is not None else f"{'-':>9}"
            what = t.error or f"{t.question or t.label} -> {t.reply[:70]}"
            lines.append(f"{i:>2}  {c}  {sv}  {what}")
        lines.append("")
        cl = s["client"]
        if cl["count"]:
            lines.append(f"End of speech -> first bot audio (participant side): median {cl['median_ms']:.0f} ms, "
                         f"p90 {cl['p90_ms']:.0f} ms over {cl['count']} turns; "
                         f"{s['within_target']}/{cl['count']} within {self.target_ms:.0f} ms")
        for name, st in s["stages"].items():
            if st["count"]:
                lines.append(f"  {name:<22} median {st['median_ms']:7.0f}  p90 {st['p90_ms']:7.0f}")
        if self.video_fps is not None:
            lines.append(f"Video received: {self.video_fps:.1f} fps")
        if s["failed"]:
            lines.append(f"Failed turns: {', '.join(s['failed'])}")
        return "\n".join(lines)


class _Mic(MediaStreamTrack):
    """Real-time 48 kHz mono track: silence, plus whatever is queued."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._queue = np.zeros(0, dtype=np.int16)
        self._start: float | None = None
        self._pts = 0

    def say(self, pcm16k: np.ndarray) -> None:
        self._queue = np.concatenate([self._queue, resample(pcm16k, IN_RATE, 48_000)])

    @property
    def busy(self) -> bool:
        return len(self._queue) > 0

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


class _Participant:
    def __init__(self, url: str, token: str = ""):
        self.url = url.rstrip("/")
        self.token = token
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.mic = _Mic()
        self.messages: list[dict] = []
        self.loud_at: list[float] = []  # wall clock (s) of each loud bot audio frame
        self.video_frames = 0
        self.video_first: float | None = None
        self.video_last: float | None = None
        self.offset_ms = 0.0  # server clock minus local clock
        self._best_rtt = float("inf")
        self._opened = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

    async def connect(self, http: aiohttp.ClientSession) -> None:
        self.pc.addTransceiver(self.mic, direction="sendrecv")
        self.pc.addTransceiver("video", direction="recvonly")
        self.channel = self.pc.createDataChannel("control")
        self.channel.on("open", self._opened.set)
        self.channel.on("message", self._on_message)
        self.pc.on("track", lambda track: self._tasks.append(asyncio.ensure_future(self._consume(track))))
        await self.pc.setLocalDescription(await self.pc.createOffer())
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        async with http.post(self.url + "/api/offer", headers=headers, json={
                "sdp": self.pc.localDescription.sdp, "type": self.pc.localDescription.type,
                "client": "bench"}) as resp:
            if resp.status != 200:
                if resp.status == 401:
                    raise RuntimeError("offer refused: the API token is missing or wrong (STANDIN_API_TOKEN)")
                raise RuntimeError(f"offer refused: HTTP {resp.status}: {(await resp.text())[:200]}")
            answer = await resp.json()
        await self.pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
        await asyncio.wait_for(self._opened.wait(), 20)

    def _on_message(self, raw: str) -> None:
        msg = json.loads(raw)
        if msg.get("type") == "pong" and isinstance(msg.get("t0"), (int, float)):
            t3 = time.time() * 1000
            rtt = t3 - msg["t0"]
            if rtt < self._best_rtt:
                self._best_rtt = rtt
                self.offset_ms = msg["t1"] - (msg["t0"] + t3) / 2
        self.messages.append(msg)

    async def _consume(self, track) -> None:
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            now = time.time()
            if track.kind == "audio":
                if np.abs(frame.to_ndarray()).max() > LOUD:
                    self.loud_at.append(now)
            else:
                self.video_frames += 1
                self.video_first = self.video_first or now
                self.video_last = now

    def send(self, **msg: Any) -> None:
        self.channel.send(json.dumps(msg))

    def of(self, kind: str, since: int = 0) -> list[dict]:
        return [m for m in self.messages[since:] if m.get("type") == kind]

    async def sync_clock(self, probes: int = 8) -> None:
        for _ in range(probes):
            self.send(type="ping", t0=time.time() * 1000)
            await asyncio.sleep(0.1)

    def state(self) -> str:
        states = self.of("state")
        return states[-1]["state"] if states else ""

    async def until(self, cond, timeout: float, what: str) -> None:
        end = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > end:
                raise TimeoutError(f"timed out waiting for {what}")
            await asyncio.sleep(0.02)

    async def bot_done(self, timeout: float) -> None:
        """Wait until the bot is not speaking and no bot audio for QUIET_DONE_S."""
        def quiet() -> bool:
            last = self.loud_at[-1] if self.loud_at else 0.0
            return self.state() != "speaking" and time.time() - last > QUIET_DONE_S
        await self.until(quiet, timeout, "the bot to finish speaking")

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await self.pc.close()


async def run_bench(url: str, questions: list[Question], *, target_ms: float = 4000.0,
                    turn_timeout_s: float = 30.0, stop_call: bool = True, token: str | None = None) -> Report:
    """``token`` defaults to STANDIN_API_TOKEN from the environment (never a command-line
    argument, which would be visible in the process list)."""
    if token is None:
        token = os.environ.get("STANDIN_API_TOKEN", "")
    report = Report(url=url, started=time.strftime("%Y-%m-%d %H:%M:%S"), turns=[], target_ms=target_ms)
    peer = _Participant(url, token)
    async with aiohttp.ClientSession() as http:
        try:
            await peer.connect(http)
            await peer.sync_clock()
            t0 = time.time()
            peer.send(type="start", test=True)
            await peer.until(lambda: any(m.get("kind") == "disclosure" for m in peer.of("transcript")),
                             turn_timeout_s, "the opening notice")
            if peer.loud_at:
                report.opening_ms = round((peer.loud_at[0] - t0) * 1000, 1)
            await peer.bot_done(turn_timeout_s)
            video_from = peer.video_frames, time.time()

            for q in questions:
                report.turns.append(await _ask(peer, q, turn_timeout_s))

            frames, since = peer.video_frames - video_from[0], time.time() - video_from[1]
            report.video_fps = round(frames / since, 1) if since > 0 else None
            if stop_call:
                peer.send(type="stop")
                try:
                    await peer.until(lambda: peer.state() == "ended", turn_timeout_s * 2, "the call to end")
                except TimeoutError as exc:
                    log.warning("%s", exc)
        finally:
            await peer.close()
    return report


async def _ask(peer: _Participant, q: Question, timeout: float) -> TurnResult:
    result = TurnResult(label=q.label, question=q.text)
    mark = len(peer.messages)
    peer.mic.say(np.concatenate([q.pcm16k, np.zeros(IN_RATE, dtype=np.int16)]))
    try:
        await peer.until(lambda: peer.of("turn_eos", mark), timeout, "the end of the question")
        eos = peer.of("turn_eos", mark)[0]
        result.turn = eos["turn"]
        eos_local = (eos["t"] - peer.offset_ms) / 1000  # server's end of speech, on our clock

        def first_audio() -> float | None:
            return next((t for t in peer.loud_at if t > eos_local), None)

        await peer.until(lambda: first_audio() is not None, timeout, "the bot's first audio")
        result.client_ms = round((first_audio() + peer.offset_ms / 1000) * 1000 - eos["t"], 1)
        peer.send(type="client_latency", turn=result.turn, ms=result.client_ms)

        await peer.until(lambda: any(m["turn"] == result.turn for m in peer.of("metrics", mark)),
                         timeout, "the turn metrics")
        metrics = next(m for m in peer.of("metrics", mark) if m["turn"] == result.turn)
        result.stages = {k: float(v) for k, v in (metrics.get("stages") or {}).items() if v is not None}
        if metrics.get("eos_to_audio_ms") is not None:
            result.server_eos_to_audio_ms = float(metrics["eos_to_audio_ms"])
        await peer.bot_done(timeout)
    except TimeoutError as exc:
        result.error = str(exc)
        try:
            await peer.bot_done(timeout)
        except TimeoutError:
            pass
    lines = peer.of("transcript", mark)
    result.heard = " ".join(m["text"] for m in lines if m.get("role") == "participant")
    result.reply = " ".join(m["text"] for m in lines if m.get("role") == "bot")
    return result


# ---------------------------------------------------------------------- inputs
def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: need 16-bit PCM")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if w.getnchannels() > 1:
            pcm = pcm.reshape(-1, w.getnchannels()).mean(axis=1).astype(np.int16)
        return resample(pcm, w.getframerate(), IN_RATE)


def questions_from_wavs(folder: Path) -> list[Question]:
    files = sorted(folder.glob("*.wav"))
    if not files:
        raise ValueError(f"no .wav files in {folder}")
    return [Question(label=f.stem, pcm16k=read_wav(f)) for f in files]


async def questions_from_text(path: Path, tts_url: str, engine: str) -> list[Question]:
    from .engines.remote import RemoteTTS

    texts = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if not texts:
        raise ValueError(f"no questions in {path}")
    tts = RemoteTTS(tts_url, engine=engine)
    out = []
    try:
        for i, text in enumerate(texts, 1):
            chunks = [c async for c in tts.synthesize(text)]
            pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
            out.append(Question(label=f"q{i}", pcm16k=resample(pcm, tts.sample_rate, IN_RATE), text=text))
    finally:
        await tts.aclose()
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m standin.bench", description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:8080", help="orchestrator base URL")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--questions", type=Path, help="text file, one question per line (spoken by the TTS service)")
    src.add_argument("--wav-dir", type=Path, help="folder of recorded questions (*.wav)")
    p.add_argument("--tts-url", default="http://tts:9002")
    p.add_argument("--tts-engine", default="kokoro")
    p.add_argument("--repeat", type=int, default=1, help="ask the whole list this many times")
    p.add_argument("--target-ms", type=float, default=4000.0)
    p.add_argument("--turn-timeout-s", type=float, default=30.0)
    p.add_argument("--keep-call", action="store_true", help="do not end the call afterwards")
    p.add_argument("--out", type=Path, help="write the full report as JSON here")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    async def go() -> Report:
        if args.wav_dir:
            qs = questions_from_wavs(args.wav_dir)
        else:
            qs = await questions_from_text(args.questions, args.tts_url, args.tts_engine)
        qs = [Question(f"{q.label}#{r + 1}" if args.repeat > 1 else q.label, q.pcm16k, q.text)
              for r in range(args.repeat) for q in qs]
        return await run_bench(args.url, qs, target_ms=args.target_ms,
                               turn_timeout_s=args.turn_timeout_s, stop_call=not args.keep_call)

    report = asyncio.run(go())
    print(report.render_text())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report.to_json(), indent=2), encoding="utf-8")
        print(f"\nReport written to {args.out}")
    s = report.summary()
    return 0 if s["answered"] == s["turns"] and not s["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
