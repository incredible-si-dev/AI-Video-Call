from __future__ import annotations

import asyncio

import numpy as np

from standin.audio import IN_RATE, downsample_48k_to_16k
from standin.engines.base import ToolCall
from standin.engines.fake import ScriptedLLM, ScriptedSTT, speech_like
from standin.policy import disclosure
from standin.tools.base import ToolResult

LONG = "This is a fairly long answer that keeps going for a while. " * 6


class SlowTool:
    name = "search_documents"
    kind = "docs"
    description = "test"
    parameters = {"type": "object", "properties": {"query": {"type": "string"}}}

    def __init__(self, delay: float, result: ToolResult | None = None):
        self.delay = delay
        self.result = result or ToolResult("[1] docs:plan.md\nThe launch is planned for March.", sources=["docs:plan.md"])
        self.calls = 0
        self.cancelled = False

    async def run(self, args):
        self.calls += 1
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return self.result


def lookup(text: str = "The launch is planned for March."):
    return [[ToolCall("c1", "search_documents", {"query": "launch"})], text]


# ---------------------------------------------------------------- the AI notice

async def test_opening_notice_is_spoken_first_and_in_full(harness, cfg):
    h = harness()
    await h.session.start()
    assert h.session.state == "listening" and not h.session._disclosed
    await h.until(lambda: h.session._disclosed)
    assert h.tts.spoken == [disclosure.opening(cfg)]
    first = h.session.transcript.lines[0]
    assert first.role == "bot" and first.kind == "disclosure" and not first.interrupted
    assert "an AI stand-in for Vlad" in first.text and first.text.startswith("Hi all.")
    assert h.llm.requests == []  # the notice never goes through the LLM


async def test_nothing_is_answered_before_the_notice_is_complete(harness):
    h = harness()
    await h.session.start()
    h.session.inject_text("Quick question while you talk")
    await h.until(lambda: len(h.session.transcript.lines) >= 1, pump=False)
    assert h.llm.requests == []
    await h.until(lambda: h.session._disclosed)
    await h.idle()
    assert h.llm.requests == []
    assert [l.role for l in h.session.transcript.lines] == ["participant", "bot"]


async def test_a_participant_cannot_cut_the_notice_short(harness):
    h = harness()
    await h.session.start()
    await h.until(lambda: h.session._playing is not None)
    await h.play(300)
    h.feed(speech_like(1.0, seed=5))  # someone talks over it
    assert h.session.playout.is_speaking and h.session._playing.protected
    await h.until(lambda: h.session._disclosed)
    assert not h.session.transcript.lines[0].interrupted


async def test_identity_question_gets_the_notice_not_the_llm(harness, cfg):
    h = harness(stt=ScriptedSTT(["Wait, are you a real person?"]))
    await h.open()
    h.say()
    await h.idle()
    assert h.llm.requests == []
    assert h.bot_lines()[-1] == disclosure.on_request(cfg)
    assert h.session.transcript.lines[-1].kind == "disclosure"


async def test_redisclose_hotkey_and_resume_after_takeover(harness, cfg):
    h = harness()
    await h.open()
    h.session.redisclose()
    await h.idle()
    assert h.bot_lines()[-1] == disclosure.on_request(cfg)

    h.session.set_takeover(True)
    h.say()  # the owner's conversation is still transcribed, but the bot stays out of it
    await h.idle()
    assert h.llm.requests == [] and h.session.transcript.lines[-1].role == "participant"
    h.session.set_takeover(False)
    await h.idle()
    assert h.bot_lines()[-1] == disclosure.on_resume(cfg)
    assert h.types("state")[-1]["paused"] is False


async def test_mute_during_the_notice_means_it_is_said_again(harness, cfg):
    h = harness()
    await h.session.start()
    await h.until(lambda: h.session._playing is not None)
    await h.play(200)
    h.session.set_muted(True)
    assert not h.session.playout.is_speaking  # silent at once
    await h.play(500)
    assert not h.session._disclosed
    h.session.inject_text("Hello?")
    await h.until(lambda: h.session.transcript.lines[-1].role == "participant", pump=False)
    assert h.llm.requests == []

    h.session.set_muted(False)
    await h.until(lambda: h.session._disclosed)
    assert h.tts.spoken == [disclosure.opening(cfg)] * 2
    assert h.session.transcript.lines[0].interrupted and not h.session.transcript.lines[-1].interrupted


# ---------------------------------------------------------------- replies and rules

async def test_reply_flow_states_transcript_and_metrics(harness):
    h = harness(llm=ScriptedLLM(["It's going well. We shipped the first part."]))
    await h.open()
    h.events.clear()
    # One feed call, so the timestamps inside it are spread as they would be live.
    h.session.feed_audio(np.concatenate([speech_like(1.0), np.zeros(int(0.8 * IN_RATE), dtype=np.int16)]))
    await h.idle()

    assert [l.text for l in h.session.transcript.lines[-2:]] == [
        "How is the project going?", "It's going well. We shipped the first part."]
    states = [e["state"] for e in h.types("state")]
    assert states == ["thinking", "speaking", "listening"]
    assert h.types("turn_eos")[0]["turn"] == 1
    metrics = h.types("metrics")[0]
    assert metrics["turn"] == 1 and metrics["first_audio_kind"] == "reply"
    assert set(metrics["stages"]) == {"vad_wait", "stt", "llm_first_token", "llm_first_sentence", "tts", "avatar", "playout"}
    # The 0.6 s VAD silence is part of the measured response time.
    assert 550 <= metrics["stages"]["vad_wait"] <= 700
    assert metrics["eos_to_audio_ms"] >= metrics["stages"]["vad_wait"]
    # The LLM saw the fixed rules and the participant's words.
    request = h.llm.requests[0]
    assert "Never make commitments" in request[0]["content"]
    assert request[-1] == {"role": "user", "content": "How is the project going?"}


async def test_blocked_topic_is_declined_and_noted(harness):
    h = harness(stt=ScriptedSTT(["So what is Vlad's salary now?"]))
    await h.open()
    h.say()
    await h.idle()
    assert h.llm.requests == []
    assert "not something I can get into" in h.bot_lines()[-1]
    assert h.session.transcript.lines[-1].kind == "decline"
    assert any("salary" in f for f in h.session.follow_ups)


async def test_commitment_from_the_model_never_reaches_the_call(harness):
    h = harness(llm=ScriptedLLM(["Sure. I promise it will be done by Friday. Anything else?"]))
    await h.open()
    h.say()
    await h.idle()
    said = h.bot_lines()[-1]
    assert "promise" not in said and "Friday" not in said
    assert said == "Sure. I can't commit to that on Vlad's behalf, but I'll pass it on. Anything else?"
    assert any("commitment" in f for f in h.session.follow_ups)


async def test_empty_model_output_asks_to_repeat(harness):
    h = harness(llm=ScriptedLLM([""]))
    await h.open()
    h.say()
    await h.idle()
    assert "say it again" in h.bot_lines()[-1]


# ---------------------------------------------------------------- interruption and echo

async def test_barge_in_stops_speech_and_the_next_turn_is_answered(harness):
    h = harness(llm=ScriptedLLM([LONG, "Sure, go ahead."]),
                stt=ScriptedSTT(["Tell me everything.", "Sorry, one thing first."]))
    await h.open()
    h.say()
    await h.until(lambda: h.session.state == "speaking")
    await h.play(400)
    assert h.session.playout.is_speaking
    h.feed(speech_like(0.5, seed=3))  # a person starts talking
    assert not h.session.playout.is_speaking
    interrupted = [l for l in h.session.transcript.lines if l.interrupted]
    assert len(interrupted) == 1 and LONG.startswith(interrupted[0].text[:20])
    assert len(interrupted[0].text) < len(LONG.strip())

    h.feed(np.zeros(int(0.8 * IN_RATE), dtype=np.int16))
    await h.idle()
    assert h.bot_lines()[-1] == "Sure, go ahead."
    # The model was told what it had actually said before being cut off.
    assert h.llm.requests[1][-2]["content"] == interrupted[0].text


async def test_the_bots_own_echo_is_not_an_interruption(harness):
    h = harness(llm=ScriptedLLM([LONG]), stt=ScriptedSTT(["Tell me everything.", "SHOULD NOT BE TRANSCRIBED"]))
    await h.session.start()
    # During the opening notice the bot's voice comes straight back, 200 ms late.
    await h.until(lambda: h.session._playing is not None)
    backlog = np.zeros(int(0.2 * IN_RATE), dtype=np.int16)

    async def play_with_echo(ms: int) -> None:
        nonlocal backlog
        for _ in range(ms // 20):
            out = downsample_48k_to_16k(h.session.playout.pull_audio())
            backlog = np.concatenate([backlog, (out * 0.4).astype(np.int16)])
            h.session.feed_audio(backlog[:len(out)])
            backlog = backlog[len(out):]
            await asyncio.sleep(0)

    while not h.session._disclosed:
        await play_with_echo(100)
    assert h.session.echo.delay_ms is not None and abs(h.session.echo.delay_ms - 200) <= 60
    while h.session.turns.active:  # let the echo of the notice die away
        await play_with_echo(100)
    echoes_so_far = h.session.echo_turns
    assert echoes_so_far >= 1 and len(h.stt.calls) == 0

    h.session.inject_text("Tell me everything.")
    for _ in range(200):
        if h.session.state == "speaking":
            break
        await play_with_echo(20)
    assert h.session.state == "speaking"
    await play_with_echo(2000)
    assert h.session.playout.is_speaking  # two seconds of its own echo did not stop it
    assert not any(l.interrupted for l in h.session.transcript.lines)

    # A real person over the echo does stop it.
    person = speech_like(1.0, seed=11)
    for i in range(0, len(person), 320):
        out = downsample_48k_to_16k(h.session.playout.pull_audio())
        backlog = np.concatenate([backlog, (out * 0.4).astype(np.int16)])
        h.session.feed_audio((backlog[:320] * 0.5 + person[i:i + 320]).astype(np.int16))
        backlog = backlog[320:]
        if not h.session.playout.is_speaking:
            break
    assert not h.session.playout.is_speaking
    assert i <= 0.9 * IN_RATE  # within 0.9 s of the person starting to talk
    assert h.session.transcript.lines[-1].interrupted


async def test_speaking_again_while_the_bot_is_thinking_merges_the_turns(harness):
    h = harness(llm=ScriptedLLM(["Never said.", "Both parts answered."], first_token_delay=0.3),
                stt=ScriptedSTT(["Can you check the deployment", "and also the database migration?"]))
    await h.open()
    h.say(seed=1)
    await h.until(lambda: len(h.llm.requests) == 1, pump=False)
    h.say(seed=2)  # carries on before the bot has said anything
    await h.idle()
    assert "Never said." not in " ".join(h.bot_lines())
    assert h.bot_lines()[-1] == "Both parts answered."
    assert h.llm.requests[1][-1]["content"] == "Can you check the deployment and also the database migration?"


# ---------------------------------------------------------------- lookups

async def test_fast_lookup_needs_no_filler_and_records_what_was_opened(harness):
    tool = SlowTool(0.0)
    h = harness(llm=ScriptedLLM(lookup()), tools=[tool])
    await h.open()
    h.say()
    await h.idle()
    assert h.bot_lines()[-1] == "The launch is planned for March."
    assert h.session.opened_sources == ["docs:plan.md"]
    assert h.session.turn_metrics[-1].used_tools == ["search_documents"]
    # Second request carried the tool call and its result back to the model.
    roles = [m["role"] for m in h.llm.requests[1]]
    assert roles[-2:] == ["assistant", "tool"] and "March" in h.llm.requests[1][-1]["content"]


async def test_slow_lookup_gets_both_filler_lines_then_the_answer(harness):
    tool = SlowTool(0.25)  # thresholds in this config: 0.05 s, 0.15 s, give up at 0.4 s
    h = harness(llm=ScriptedLLM(lookup()), tools=[tool])
    await h.open()
    h.say()
    await h.idle()
    assert h.bot_lines()[-1] == (
        "Give me a sec, I'm checking Vlad's notes. "
        "Still here, the connection's fine. This is just taking a bit longer. "
        "The launch is planned for March."
    )
    assert h.types("metrics")[-1]["first_audio_kind"] == "filler"
    assert h.session.follow_ups == []


async def test_lookup_that_never_returns_is_abandoned_with_a_follow_up(harness):
    tool = SlowTool(30.0)
    h = harness(llm=ScriptedLLM(lookup()), tools=[tool])
    await h.open()
    h.say()
    await h.idle()
    said = h.bot_lines()[-1]
    assert said.endswith("I couldn't find that quickly enough, so Vlad will follow up with you on it.")
    assert "checking Vlad's notes" in said and "connection's fine" in said
    assert tool.cancelled
    assert any("took too long" in f for f in h.session.follow_ups)
    assert h.session.state == "listening"


async def test_private_messages_are_paraphrased_not_quoted(harness):
    private = "[2025-03-01] Alice: honestly I think the vendor is going to miss the deadline again and we should plan for it"
    tool = SlowTool(0.0, ToolResult(f"[1] PRIVATE chat:alice\n{private}", sources=["chat:alice"], private_texts=[private]))
    h = harness(llm=ScriptedLLM(lookup(
        "Alice wrote: honestly I think the vendor is going to miss the deadline again and we should plan for it.")),
        tools=[tool])
    await h.open()
    h.say()
    await h.idle()
    assert "vendor is going to miss" not in h.bot_lines()[-1]
    assert "rather not quote" in h.bot_lines()[-1]


# ---------------------------------------------------------------- mute, stop, long calls

async def test_mute_silences_at_once_and_keeps_listening(harness):
    h = harness(llm=ScriptedLLM([LONG]), stt=ScriptedSTT(["Tell me everything.", "Are you still there?"]))
    await h.open()
    h.say()
    await h.until(lambda: h.session.state == "speaking")
    await h.play(300)
    h.session.set_muted(True)
    assert not h.session.playout.is_speaking
    assert not (await h.play(200)).any()
    assert h.types("state")[-1]["muted"] is True
    requests = len(h.llm.requests)
    h.say(seed=4)
    await h.idle()
    assert len(h.llm.requests) == requests  # heard and transcribed, not answered
    assert h.session.transcript.lines[-1].text == "Are you still there?"


async def test_stop_ends_everything_and_is_idempotent(harness):
    h = harness(llm=ScriptedLLM([LONG]))
    await h.open()
    h.say()
    await h.until(lambda: h.session.state == "speaking")
    await h.session.stop()
    await h.session.stop()
    assert h.session.state == "ended" and not h.session.playout.is_speaking
    h.say()  # audio after hang-up is ignored
    assert h.session.status()["turns"] == 1


async def test_long_call_folds_old_turns_into_a_summary(harness, cfg):
    cfg.llm.recent_chars = 300
    replies = [f"Answer number {i} with some extra words to fill space." for i in range(8)]
    script: list = []
    for r in replies:
        script.append(r)
    h = harness(llm=ScriptedLLM(), stt=ScriptedSTT([f"Question number {i} about the project plan?" for i in range(8)]))
    await h.open()
    for i in range(8):
        h.say(seed=i)
        await h.idle()
        if h.session._compact_task:
            await h.session._compact_task
    conv = h.session.conversation
    assert conv.summary  # older turns were summarised
    assert sum(len(t["content"]) for t in conv.turns) < 900
    assert len(h.session.transcript.lines) == 17  # the transcript itself keeps everything
