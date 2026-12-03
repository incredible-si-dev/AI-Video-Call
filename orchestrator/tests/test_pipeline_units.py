from __future__ import annotations

import numpy as np

from standin.audio import FRAME_SAMPLES, IN_RATE, TICK_SAMPLES, downsample_48k_to_16k, pad_to_ticks, resample
from standin.config import TurnConfig
from standin.engines.fake import DrawnAvatar, EnergyVAD, ScriptedLLM, speech_like
from standin.pipeline.chunker import SentenceChunker
from standin.pipeline.conversation import Conversation
from standin.pipeline.playout import AVPlayout
from standin.pipeline.records import TurnMetrics, latency_stats
from standin.pipeline.turns import EchoGate, TurnDetector, text_is_echo

SILENCE = lambda s: np.zeros(int(s * IN_RATE), dtype=np.int16)  # noqa: E731


# ---------------------------------------------------------------- audio helpers

def test_resample_and_padding():
    x = (np.sin(np.arange(2400) / 10) * 10000).astype(np.int16)
    assert len(resample(x, 24_000, 48_000)) == 4800
    assert len(downsample_48k_to_16k(np.zeros(960, dtype=np.int16))) == 320
    assert len(pad_to_ticks(np.zeros(TICK_SAMPLES + 5, dtype=np.int16))) == 2 * TICK_SAMPLES


# ---------------------------------------------------------------- chunker

def test_chunker_emits_sentences_as_they_complete():
    c = SentenceChunker()
    out = []
    for token in ["Yes", ", it", " works. ", "The v", "ersion is 3.5 now", "! Dr.", " Smith agreed", "."]:
        out += c.feed(token)
    assert out == ["Yes, it works.", "The version is 3.5 now!"]
    assert c.flush() == ["Dr. Smith agreed."]
    assert c.flush() == []


def test_chunker_breaks_very_long_runs_at_a_comma():
    c = SentenceChunker(max_chars=60)
    out = c.feed("this goes on and on, with a clause here, and another clause there, and still no full stop anywhere")
    assert out and all(len(s) <= 60 for s in out)
    assert out[0].endswith(",")


# ---------------------------------------------------------------- turn detector

def _detector(**kw) -> TurnDetector:
    return TurnDetector(EnergyVAD(), TurnConfig(**kw))


def test_turn_start_and_end_with_true_end_of_speech_time():
    det = _detector()
    audio = np.concatenate([SILENCE(0.5), speech_like(1.0), SILENCE(1.0)])
    events = det.feed(audio, now=100.0)  # one call: the last sample arrived at t=100
    assert [e.kind for e in events] == ["start", "end"]
    end = events[1]
    # Speech ended about 1.0 s before the last sample; the end was detected about 0.6 s after that.
    assert abs((100.0 - end.speech_end_t) - 1.0) < 0.1
    assert abs((end.t - end.speech_end_t) - 0.6) < 0.08
    assert 1.0 * IN_RATE <= len(end.audio) <= 1.6 * IN_RATE  # speech plus pre-roll and a little tail


def test_short_noise_is_not_a_turn_and_pauses_do_not_split():
    det = _detector()
    assert det.feed(np.concatenate([speech_like(0.1), SILENCE(1.0)]), 1.0) == []
    talk = np.concatenate([speech_like(0.6, 1), SILENCE(0.3), speech_like(0.6, 2), SILENCE(0.8)])
    assert [e.kind for e in det.feed(talk, 5.0)] == ["start", "end"]


def test_chunked_feeding_matches_and_exposes_audio_in_progress():
    det = _detector()
    audio = np.concatenate([speech_like(0.8), SILENCE(0.1)])
    kinds = []
    for i in range(0, len(audio), 320):
        kinds += [e.kind for e in det.feed(audio[i:i + 320], 0.0)]
    assert kinds == ["start"] and det.active and len(det.active_audio()) > 0.5 * IN_RATE


def test_max_turn_length_forces_an_end():
    det = _detector(max_turn_s=1.0)
    events = det.feed(speech_like(2.0), 0.0)
    assert [e.kind for e in events][:2] == ["start", "end"]


# ---------------------------------------------------------------- echo gate

def _echoing_gate(delay_s: float, seed: int = 7):
    """A gate that has played 4 s of bot speech, and the audio that came back."""
    gate = EchoGate(TurnConfig())
    rng = np.random.default_rng(seed)
    bot = speech_like(4.0, seed=seed)
    gate.add_reference(bot)
    gate.add_reference(SILENCE(delay_s))
    came_back = (bot * 0.3 + rng.normal(0, 60, len(bot))).astype(np.int16)  # quieter, with noise
    return gate, came_back


def test_echo_gate_learns_the_delay_then_judges_short_stretches():
    gate, came_back = _echoing_gate(0.5)
    other = speech_like(1.5, seed=99)

    assert gate.delay_ms is None
    assert not gate.is_echo(came_back[-6400:])  # no known echo path yet: nothing is echo
    assert not gate.learn(other) and gate.delay_ms is None  # another voice teaches it nothing
    assert gate.learn(came_back[-24000:])
    assert abs(gate.delay_ms - 500) <= 40

    short_echo, short_other = came_back[-6400:], other[:6400]
    assert gate.similarity(short_echo) > 0.7 and gate.is_echo(short_echo)
    assert gate.similarity(short_other) < 0.4 and not gate.is_echo(short_other)
    # A person talking over the echo is still a person.
    assert not gate.is_echo((short_echo * 0.5 + short_other).astype(np.int16))


def test_echo_gate_separates_echo_from_other_voices_across_many_cases():
    echo_scores, other_scores = [], []
    for seed in range(12):
        gate, came_back = _echoing_gate(0.2 + 0.1 * seed, seed=seed)
        assert gate.learn(came_back[-24000:])
        echo_scores.append(gate.similarity(came_back[-6400:]))
        other_scores.append(gate.similarity(speech_like(0.4, seed=200 + seed)))
    # Short stretches are judged at the default threshold. On synthetic audio the
    # gate misses about 2 % of echoes, so allow one miss in twelve; it must never
    # take a different voice for echo.
    threshold = TurnConfig().echo_threshold
    assert sum(s < threshold for s in echo_scores) <= 1
    assert max(other_scores) < threshold


def test_echo_gate_goes_quiet():
    gate = EchoGate(TurnConfig())
    assert not gate.recently_active(1500)
    assert gate.similarity(speech_like(0.4)) == 0.0 and not gate.learn(speech_like(1.5))
    gate.add_reference(speech_like(0.5))
    gate.add_reference(np.zeros(3 * IN_RATE, dtype=np.int16))
    assert not gate.recently_active(1500)


def test_text_echo():
    said = "I'm Vlad's assistant, an AI stand-in for Vlad."
    assert text_is_echo("an AI stand in for Vlad", said)
    assert not text_is_echo("can you send me the report", said)
    assert not text_is_echo("Vlad", said)  # too short to judge


# ---------------------------------------------------------------- playout

def _tick_audio(n: int, value: int) -> np.ndarray:
    return np.full(n * TICK_SAMPLES, value, dtype=np.int16)


async def test_playout_keeps_audio_and_video_in_step():
    avatar = DrawnAvatar(size=16)
    labels, sent = [], []
    p = AVPlayout(avatar, on_label=labels.append, on_audio=sent.append)

    assert not p.pull_audio().any() and not p.pull_audio().any()  # one idle tick
    start = p.next_cycle()
    assert start == 1
    frames = [np.full((16, 16, 3), i, dtype=np.uint8) for i in (10, 20)]
    p.push(_tick_audio(2, 500), frames, start, "A")
    assert p.is_speaking and p.queued_ms == 80

    first = p.pull_audio()
    assert len(first) == FRAME_SAMPLES and first[0] == 500 and p.current_frame()[0, 0, 0] == 10
    p.pull_audio()
    p.pull_audio()
    assert p.current_frame()[0, 0, 0] == 20 and labels == ["A"]
    p.pull_audio()
    assert not p.is_speaking
    assert not p.pull_audio().any()  # back to idle, continuing the same cycle
    assert p.next_cycle() == start + 3
    assert len(sent) == 7
    await p.wait_drained()


async def test_playout_flush_can_keep_protected_ticks():
    p = AVPlayout(DrawnAvatar(size=16))
    f = [np.zeros((16, 16, 3), dtype=np.uint8)] * 2
    p.push(_tick_audio(2, 1), f, 0, "normal")
    p.push(_tick_audio(2, 2), f, 2, "notice")
    assert p.flush(keep=lambda label: label == "notice") == 2
    assert p.is_speaking and p.pull_audio()[0] == 2
    assert p.flush() == 1 and not p.is_speaking
    await p.wait_drained()


# ---------------------------------------------------------------- conversation and metrics

async def test_conversation_merges_and_compacts():
    conv = Conversation(lambda summary: f"SYSTEM|{summary}", recent_chars=200)
    conv.add_user("first part")
    conv.add_user("second part")
    conv.add_assistant("answer")
    msgs = conv.messages()
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[1]["content"] == "first part second part"

    for i in range(6):
        conv.add_user(f"question number {i} " + "x" * 40)
        conv.add_assistant(f"answer number {i} " + "y" * 40)
    assert conv.needs_compaction()
    before = len(conv.turns)
    await conv.compact(ScriptedLLM(["Notes: they talked about numbers."]))
    assert conv.summary == "Notes: they talked about numbers."
    assert len(conv.turns) < before and conv.turns[0]["role"] == "user"
    assert "Notes: they talked" in conv.messages()[0]["content"]


def test_turn_metrics_stages_and_stats():
    m = TurnMetrics(1)
    for name, t in [("speech_end", 10.0), ("eos_detected", 10.6), ("stt_done", 10.8), ("llm_first_token", 11.0),
                    ("first_sentence", 11.3), ("tts_first_chunk", 11.4), ("avatar_first_frame", 11.55), ("first_audio", 11.6)]:
        m.mark(name, t)
    m.mark("first_audio", 99.0)  # only the first mark counts
    assert m.eos_to_audio_ms == 1600.0
    assert m.stages() == {"vad_wait": 600.0, "stt": 200.0, "llm_first_token": 200.0, "llm_first_sentence": 300.0,
                          "tts": 100.0, "avatar": 150.0, "playout": 50.0}
    assert latency_stats([]) == {"count": 0}
    stats = latency_stats([float(v) for v in range(100, 2100, 100)])  # 20 turns
    assert stats == {"count": 20, "median_ms": 1050.0, "p90_ms": 1800.0}
