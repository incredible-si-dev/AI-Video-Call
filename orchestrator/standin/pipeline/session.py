"""One call, from the opening notice to the hang-up.

Audio in  -> turn detector -> STT -> rules -> LLM (+ read-only tools) -> sentence
chunker -> speech guard -> TTS -> avatar -> playout timeline -> audio/video out.

Three things are decided here in code rather than left to the model:
the AI notice (always spoken first, cannot be interrupted or skipped), what
counts as an interruption (real speech, not the bot's own echo), and that the
bot never sits silent while a lookup runs.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..audio import EMPTY, IN_RATE, OUT_RATE, TICK_SAMPLES, downsample_48k_to_16k, pad_to_ticks, resample
from ..config import Config
from ..engines.base import Engines, TextDelta, ToolCall
from ..policy import disclosure
from ..policy.guards import SpeechGuard, decline_line, match_blocked
from ..policy.prompt import system_prompt
from ..tools.base import ToolRegistry
from .chunker import SentenceChunker
from .conversation import Conversation
from .playout import AVPlayout
from .records import Transcript, TurnMetrics, latency_stats
from .turns import EchoGate, TurnDetector, TurnEvent, text_is_echo

log = logging.getLogger(__name__)

_BLOCK = TICK_SAMPLES * 5  # audio is handed to the avatar 200 ms at a time
_MAX_QUEUED_MS = 4000  # do not synthesize further ahead than this
_NOTICE_RANK = {"request": 1, "resume": 2, "opening": 3}
_TAIL = int(1.5 * IN_RATE)  # incoming audio kept for learning the echo delay
_LEARN_EVERY = IN_RATE // 2


@dataclass(eq=False)
class Reply:
    """One stretch of bot speech: an answer, a notice or a decline."""

    id: int
    kind: str  # reply | disclosure | decline
    metrics: TurnMetrics | None = None
    protected: bool = False  # the AI notice: cannot be interrupted by a participant
    notice: str | None = None  # opening | request | resume
    started: list[str] = field(default_factory=list)  # sentences whose audio began playing
    queued: int = 0
    cancelled: bool = False
    finished: bool = False
    gave_up: bool = False
    in_lookup: bool = False
    gen: asyncio.Task | None = None
    watchdog: asyncio.Task | None = None


@dataclass(eq=False)
class Speech:
    reply: Reply
    text: str = ""
    kind: str = "reply"  # reply | filler
    end: bool = False  # marks the end of the reply
    heard: bool = False  # its audio has started playing


@dataclass
class _Candidate:
    """Speech heard while the bot is audible on a call known to echo:
    an interruption, or the bot's own voice coming back?"""

    pending: int = 0  # samples heard since the last check
    echo_checks: int = 0
    real: bool = False


class CallSession:
    def __init__(
        self,
        cfg: Config,
        engines: Engines,
        tools: ToolRegistry | None = None,
        emit: Callable[[dict[str, Any]], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cfg = cfg
        self.id = uuid.uuid4().hex[:8]
        self.test = False  # benchmark call: saved, but not delivered or added to memory
        self.engines = engines
        self.tools = tools or ToolRegistry()
        self._emit_cb = emit
        self._now = clock

        self.transcript = Transcript()
        self.turn_metrics: list[TurnMetrics] = []
        self.follow_ups: list[str] = []
        self.opened_sources: list[str] = []
        self.echo_turns = 0

        self.guard = SpeechGuard(cfg)
        self.echo = EchoGate(cfg.turns)
        self.turns = TurnDetector(engines.vad, cfg.turns)
        self.playout = AVPlayout(engines.avatar, on_label=self._on_label, on_audio=self._on_audio_out)
        self.conversation = Conversation(
            lambda summary: system_prompt(cfg, bool(self.tools), summary), cfg.llm.recent_chars
        )

        self.state = "idle"
        self._started = False
        self._ended = False
        self._muted = False
        self._paused = False
        self._disclosed = False  # the opening notice has been spoken in full
        self._owed_notice: str | None = None
        self._active: list[Reply] = []
        self._playing: Reply | None = None
        self._reply_ids = 0
        self._turn_no = 0
        self._cand: _Candidate | None = None
        self._turn_began_audible = False
        self._in_tail = EMPTY
        self._since_learn = 0
        self._last_user_text = ""
        self._speech_q: asyncio.Queue[Speech] = asyncio.Queue()
        self._turn_q: asyncio.Queue[tuple[np.ndarray | None, str | None, TurnMetrics]] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._reply_task: asyncio.Task | None = None
        self._compact_task: asyncio.Task | None = None

    # ------------------------------------------------------------------ control

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._tasks = [asyncio.create_task(self._speaker()), asyncio.create_task(self._turn_worker())]
        self._set_state("listening")
        self._say_notice("opening")

    async def stop(self) -> None:
        if self._ended:
            return
        self._ended = True
        self._interrupt(force=True)
        tasks = [t for t in (*self._tasks, self._reply_task, self._compact_task) if t]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._set_state("ended")

    def attach(self, emit: Callable[[dict[str, Any]], None] | None) -> None:
        """Point events at a (re)connected client and tell it where things stand."""
        self._emit_cb = emit
        self._emit_state()

    def set_muted(self, on: bool) -> None:
        if on == self._muted:
            return
        self._muted = on
        if on:
            self._interrupt(force=True)
        self._emit_state()
        self._flush_owed()

    def set_takeover(self, on: bool) -> None:
        if on == self._paused:
            return
        self._paused = on
        if on:
            self._interrupt(force=True)
        else:
            # People were just talking to the owner. Say who is speaking now.
            self._owe("resume")
        self._emit_state()
        self._flush_owed()

    def redisclose(self) -> None:
        self._say_notice("request")

    def client_latency(self, turn: int, ms: float) -> None:
        for m in self.turn_metrics:
            if m.turn == turn:
                m.client_ms = round(float(ms), 1)
                log.info("turn_latency_client %s", json.dumps({"call": self.id, "turn": turn, "ms": m.client_ms}))
                return

    def status(self) -> dict[str, Any]:
        server = [m.eos_to_audio_ms for m in self.turn_metrics if m.eos_to_audio_ms is not None]
        client = [m.client_ms for m in self.turn_metrics if m.client_ms is not None]
        return {
            "id": self.id, "test": self.test, "state": self.state, "muted": self._muted, "paused": self._paused,
            "disclosed": self._disclosed, "turns": self._turn_no, "echo_turns": self.echo_turns,
            "echo_delay_ms": self.echo.delay_ms,
            "latency_server": latency_stats(server), "latency_client": latency_stats(client),
        }

    # ------------------------------------------------------------------ audio in

    def feed_audio(self, pcm16k: np.ndarray) -> None:
        """Call audio, 16 kHz mono int16, as it arrives."""
        if not self._started or self._ended:
            return
        self._in_tail = np.concatenate([self._in_tail, pcm16k])[-_TAIL:]
        for ev in self.turns.feed(pcm16k, self._now()):
            if ev.kind == "start":
                self._on_speech_start()
            else:
                self._on_speech_end(ev)
        self._poll_candidate(len(pcm16k))
        # While the bot is audible, keep checking whether its voice comes back and with what delay.
        self._since_learn += len(pcm16k)
        if self._since_learn >= _LEARN_EVERY and self.echo.recently_active(self.cfg.turns.echo_tail_ms):
            self._since_learn = 0
            self.echo.learn(self._in_tail)

    def inject_text(self, text: str) -> None:
        """Debug: treat ``text`` as an utterance that has just ended."""
        if not self._started or self._ended or not text.strip():
            return
        self._barge_in()
        now = self._now()
        self._queue_turn(None, text.strip(), now, now)

    def _on_speech_start(self) -> None:
        audible = self.playout.is_speaking or self.echo.recently_active(self.cfg.turns.echo_tail_ms)
        self._turn_began_audible = audible
        if audible and self.echo.delay_ms is not None:
            # This call echoes. Hold the interruption until the audio proves to be a person.
            self._cand = _Candidate(pending=self._echo_samples() // 2)
        else:
            self._cand = None
            self._barge_in()

    def _echo_samples(self) -> int:
        return int(self.cfg.turns.echo_check_ms * IN_RATE / 1000)

    def _poll_candidate(self, new_samples: int) -> None:
        c = self._cand
        if c is None or c.real or not self.turns.active:
            return
        c.pending += new_samples
        need = self._echo_samples()
        if c.pending < need:
            return
        c.pending = 0
        if self.echo.is_echo(self._in_tail[-need:]):
            c.echo_checks += 1
        else:
            c.real = True
            self._barge_in()

    def _on_speech_end(self, ev: TurnEvent) -> None:
        c, self._cand = self._cand, None
        if c is not None and not c.real:
            if c.echo_checks or self.echo.is_echo(self._in_tail[-IN_RATE:]):
                self._drop_echo_turn()
                return
            self._barge_in()  # too short to check while it lasted, but it was a person
        elif c is None and self._turn_began_audible and self.echo.learn(self._in_tail):
            # First echo of the call: the bot has already stopped for it, but from
            # now on the delay is known and it will not happen again.
            self._drop_echo_turn()
            return
        self._queue_turn(ev.audio, None, ev.speech_end_t, ev.t)

    def _drop_echo_turn(self) -> None:
        self.echo_turns += 1
        log.debug("call %s: dropped a turn that was the bot's own echo", self.id)
        self._settle_state()

    def _queue_turn(self, audio: np.ndarray | None, text: str | None, speech_end_t: float, detected_t: float) -> None:
        self._turn_no += 1
        m = TurnMetrics(self._turn_no)
        m.mark("speech_end", speech_end_t)
        m.mark("eos_detected", detected_t)
        self.turn_metrics.append(m)
        self._emit({"type": "turn_eos", "turn": m.turn, "t": self._wall_ms(speech_end_t)})
        if self._will_reply():
            self._set_state("thinking")
        self._turn_q.put_nowait((audio, text, m))

    def _will_reply(self) -> bool:
        return self._disclosed and not self._muted and not self._paused

    async def _turn_worker(self) -> None:
        while True:
            audio, text, m = await self._turn_q.get()
            try:
                heard = text is None
                if text is None:
                    text = (await self.engines.stt.transcribe(audio, self.cfg.bot.language)).strip()
                m.mark("stt_done", self._now())
                if not text or (heard and text_is_echo(text, self._recent_bot_text())):
                    self._settle_state()
                    continue
                self.transcript.add("participant", text)
                self._emit({"type": "transcript", "role": "participant", "text": text, "kind": "speech"})
                self.conversation.add_user(text)
                self._last_user_text = text
                if not self._will_reply():
                    self._settle_state()
                    continue
                self._start_reply(text, m)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("call %s: turn handling failed", self.id)
                self._emit({"type": "error", "message": f"turn failed: {type(exc).__name__}"})
                self._settle_state()

    def _recent_bot_text(self) -> str:
        current = " ".join(s for r in self._active for s in r.started)
        return f"{self.transcript.recent_bot_text()} {current}"

    # ------------------------------------------------------------------ interruption

    def _barge_in(self) -> None:
        if self.cfg.turns.barge_in:
            self._interrupt()

    def _interrupt(self, force: bool = False) -> bool:
        """Stop the bot talking. A participant cannot cut the AI notice short;
        mute, takeover and hang-up (``force``) can, and then the notice is owed."""
        if not force and self._playing is not None and self._playing.protected:
            return False
        if self._reply_task and not self._reply_task.done():
            self._reply_task.cancel()
        for reply in list(self._active):
            if force or not reply.protected:
                reply.cancelled = True
                self._finish_reply(reply, interrupted=True)
        self.playout.flush(None if force else (lambda item: item.reply.protected))
        return True

    # ------------------------------------------------------------------ notices

    def _owe(self, kind: str) -> None:
        if self._owed_notice is None or _NOTICE_RANK[kind] > _NOTICE_RANK[self._owed_notice]:
            self._owed_notice = kind

    def _flush_owed(self) -> None:
        if self._owed_notice and not self._muted and not self._paused and not self._ended:
            kind, self._owed_notice = self._owed_notice, None
            self._say_notice(kind)

    def _say_notice(self, kind: str) -> None:
        if not self._started or self._ended:
            return
        if not self._disclosed:
            kind = "opening"  # nothing else may be said before the full notice
        if self._muted or self._paused:
            self._owe(kind)
            return
        if any(r.protected and r.notice == kind for r in self._active):
            return  # already on its way
        text = {"opening": disclosure.opening, "request": disclosure.on_request,
                "resume": disclosure.on_resume}[kind](self.cfg)
        reply = self._new_reply("disclosure", protected=True, notice=kind)
        self._enqueue(reply, text)
        self._end_reply(reply)

    # ------------------------------------------------------------------ replying

    def _start_reply(self, text: str, m: TurnMetrics) -> None:
        prev = self._reply_task if self._reply_task and not self._reply_task.done() else None
        if prev and self.cfg.turns.barge_in:
            self._interrupt()
            prev = None
        self._reply_task = asyncio.create_task(self._reply(text, m, prev))

    async def _reply(self, text: str, m: TurnMetrics, after: asyncio.Task | None) -> None:
        if after is not None:
            await asyncio.wait({after})
        self._set_state("thinking")
        if disclosure.is_identity_question(text, self.cfg):
            m.first_audio_kind = "disclosure"
            reply = self._new_reply("disclosure", m, protected=True, notice="request")
            self._enqueue(reply, disclosure.on_request(self.cfg))
            self._end_reply(reply)
            return
        topic = match_blocked(text, self.cfg.bot.blocked_topics)
        if topic is not None:
            reply = self._new_reply("decline", m)
            self._enqueue(reply, decline_line(self.cfg))
            self._end_reply(reply)
            self.follow_ups.append(f"Blocked topic came up ({topic.name}): \"{text}\"")
            return

        owner = disclosure.owner_name(self.cfg)
        reply = self._new_reply("reply", m)
        reply.gen = asyncio.create_task(self._generate(reply))
        try:
            await reply.gen
            if reply.queued == 0 and not reply.cancelled:
                self._enqueue(reply, "Sorry, I didn't catch that. Could you say it again?")
        except asyncio.CancelledError:
            if not reply.gave_up or reply.cancelled:
                raise  # interrupted from outside
            line = self.cfg.lookup.give_up_line.replace("{owner}", owner)
            self._enqueue(reply, line)
            self.follow_ups.append(f"Lookup took too long; follow up on: \"{text}\"")
        except Exception:
            log.exception("call %s: reply generation failed", self.id)
            if not reply.cancelled:
                self._enqueue(reply, f"Sorry, I lost my thread there. {owner} will follow up on that.")
                self.follow_ups.append(f"Reply failed; follow up on: \"{text}\"")
        finally:
            self._stop_watchdog(reply)
            if not reply.cancelled:
                self._end_reply(reply)

    async def _generate(self, reply: Reply) -> None:
        m = reply.metrics
        messages = self.conversation.messages()
        specs = self.tools.specs() if self.tools else None
        rounds = self.cfg.lookup.max_tool_rounds if specs else 0
        self.guard.begin_reply()
        chunker = SentenceChunker()
        for round_no in range(rounds + 1):
            calls: list[ToolCall] = []
            said: list[str] = []
            stream = self.engines.llm.stream_chat(
                messages, specs if round_no < rounds else None, self.cfg.llm.max_tokens
            )
            async with contextlib.aclosing(stream):
                async for ev in stream:
                    if isinstance(ev, TextDelta):
                        if m:
                            m.mark("llm_first_token", self._now())
                        said.append(ev.text)
                        for sentence in chunker.feed(ev.text):
                            self._speak_checked(reply, sentence)
                    else:
                        calls.append(ev)
            for sentence in chunker.flush():
                self._speak_checked(reply, sentence)
            if not calls:
                return

            reply.in_lookup = True
            if reply.watchdog is None:
                reply.watchdog = asyncio.create_task(self._watchdog(reply, self.tools.kind_of(calls[0].name)))
            if m:
                m.used_tools.extend(c.name for c in calls)
            messages.append({
                "role": "assistant", "content": "".join(said) or None,
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.name, "arguments": json.dumps(c.arguments)}} for c in calls],
            })
            results = await asyncio.gather(*(self.tools.run(c) for c in calls))
            for call, result in zip(calls, results):
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result.text})
                self.guard.add_private(result.private_texts)
                for src in result.sources:
                    if src not in self.opened_sources:
                        self.opened_sources.append(src)

    def _speak_checked(self, reply: Reply, sentence: str) -> None:
        checked = self.guard.check(sentence)
        if checked.reason == "commitment" and checked.text is not None:
            self.follow_ups.append(f"Asked for a commitment the stand-in did not give: \"{self._last_user_text}\"")
        if checked.text is None:
            return
        if reply.in_lookup:  # the answer has arrived; no more "one moment" lines
            reply.in_lookup = False
            self._stop_watchdog(reply)
        if reply.metrics:
            reply.metrics.mark("first_sentence", self._now())
        self._enqueue(reply, checked.text)

    async def _watchdog(self, reply: Reply, kind: str) -> None:
        """Keep talking while a lookup runs, and give up rather than stall."""
        lk = self.cfg.lookup
        owner = disclosure.owner_name(self.cfg)
        await asyncio.sleep(lk.first_filler_s)
        if reply.queued == 0:  # if the model already said "let me check", don't say it twice
            line = lk.fillers.get(kind) or lk.fillers.get("web") or "Give me a sec."
            self._enqueue(reply, line.replace("{owner}", owner), kind="filler")
        await asyncio.sleep(lk.second_filler_s - lk.first_filler_s)
        self._enqueue(reply, lk.second_line.replace("{owner}", owner), kind="filler")
        await asyncio.sleep(lk.give_up_s - lk.second_filler_s)
        reply.gave_up = True
        reply.watchdog = None
        if reply.gen and not reply.gen.done():
            reply.gen.cancel()

    def _stop_watchdog(self, reply: Reply) -> None:
        if reply.watchdog is not None:
            reply.watchdog.cancel()
            reply.watchdog = None

    # ------------------------------------------------------------------ speaking

    def _new_reply(self, kind: str, m: TurnMetrics | None = None, protected: bool = False,
                   notice: str | None = None) -> Reply:
        self._reply_ids += 1
        reply = Reply(self._reply_ids, kind, m, protected, notice)
        self._active.append(reply)
        return reply

    def _enqueue(self, reply: Reply, text: str, kind: str = "reply") -> None:
        reply.queued += 1
        self._speech_q.put_nowait(Speech(reply, text, kind))

    def _end_reply(self, reply: Reply) -> None:
        self._speech_q.put_nowait(Speech(reply, end=True))

    async def _speaker(self) -> None:
        """The only place audio and video are produced, one item at a time."""
        while True:
            item = await self._speech_q.get()
            reply = item.reply
            try:
                if reply.cancelled or reply.finished:
                    continue
                if item.end:
                    await self.playout.wait_drained()
                    if not reply.cancelled:
                        self._finish_reply(reply, interrupted=False)
                    continue
                await self._synthesize(item)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("call %s: speech synthesis failed", self.id)
                self._emit({"type": "error", "message": f"speech failed: {type(exc).__name__}"})

    async def _synthesize(self, item: Speech) -> None:
        reply, m, tts = item.reply, item.reply.metrics, self.engines.tts
        buf = EMPTY
        stream = tts.synthesize(item.text)
        async with contextlib.aclosing(stream):
            async for chunk in stream:
                if reply.cancelled:
                    return
                if m:
                    m.mark("tts_first_chunk", self._now())
                buf = np.concatenate([buf, resample(chunk, tts.sample_rate, OUT_RATE)])
                while len(buf) >= _BLOCK and not reply.cancelled:
                    await self._push(item, buf[:_BLOCK])
                    buf = buf[_BLOCK:]
                while self.playout.queued_ms > _MAX_QUEUED_MS and not reply.cancelled:
                    await asyncio.sleep(0.05)
        if len(buf) and not reply.cancelled:
            await self._push(item, pad_to_ticks(buf))

    async def _push(self, item: Speech, block: np.ndarray) -> None:
        start = self.playout.next_cycle()
        frames = await self.engines.avatar.render(block, start)
        if item.reply.cancelled:
            return
        if item.reply.metrics:
            item.reply.metrics.mark("avatar_first_frame", self._now())
        self.playout.push(block, frames, start, item)

    def _on_label(self, item: Speech) -> None:
        """A sentence has started coming out of the speaker."""
        reply = item.reply
        # A sentence can reach the speaker in several blocks with a gap between
        # them when synthesis falls behind; it still starts only once.
        if reply.cancelled or reply.finished or item.heard:
            return
        item.heard = True
        reply.started.append(item.text)
        self._playing = reply
        if len(reply.started) > 1:
            return
        self._set_state("speaking")
        m = reply.metrics
        if m and "first_audio" not in m.marks:
            m.mark("first_audio", self._now())
            m.first_audio_kind = m.first_audio_kind or ("filler" if item.kind == "filler" else reply.kind)
            data = m.to_dict()
            log.info("turn_latency %s", json.dumps({"call": self.id, **data}))
            self._emit({"type": "metrics", **data})

    def _on_audio_out(self, pcm48k: np.ndarray) -> None:
        self.echo.add_reference(downsample_48k_to_16k(pcm48k))

    def _finish_reply(self, reply: Reply, interrupted: bool) -> None:
        if reply.finished:
            return
        reply.finished = True
        self._stop_watchdog(reply)
        if reply in self._active:
            self._active.remove(reply)
        if self._playing is reply:
            self._playing = None
        if reply.protected:
            if interrupted:
                self._owe(reply.notice or "request")
            else:
                self._disclosed = True
        text = " ".join(reply.started)
        if text:
            self.transcript.add("bot", text, kind=reply.kind, interrupted=interrupted)
            self._emit({"type": "transcript", "role": "bot", "text": text, "kind": reply.kind,
                        "interrupted": interrupted})
            self.conversation.add_assistant(text)
        self._settle_state()
        if self.conversation.needs_compaction() and (self._compact_task is None or self._compact_task.done()):
            self._compact_task = asyncio.create_task(self.conversation.compact(self.engines.llm))

    # ------------------------------------------------------------------ state and events

    def _settle_state(self) -> None:
        if self._ended or not self._started:
            return
        if not self._active and self._turn_q.empty() and self.state in ("thinking", "speaking"):
            self._set_state("listening")

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self._emit_state()

    def _emit_state(self) -> None:
        self._emit({"type": "state", "state": self.state, "muted": self._muted, "paused": self._paused})

    def _emit(self, event: dict[str, Any]) -> None:
        if self._emit_cb is None:
            return
        try:
            self._emit_cb(event)
        except Exception:
            log.debug("call %s: could not send %s", self.id, event.get("type"))

    def _wall_ms(self, t: float) -> float:
        return round((time.time() - (self._now() - t)) * 1000, 1)
