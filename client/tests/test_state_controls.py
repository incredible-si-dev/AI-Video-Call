import numpy as np
import pytest

from standin_client.app import Controls
from standin_client.audio_capture import FRAME_SAMPLES, FrameQueue, LoopbackAudioTrack, PcmFramer, silence_frame
from standin_client.audio_out import JitterBuffer, OutputMixer
from standin_client.connection import Backoff, should_resend_start
from standin_client.state import ClientState, LatencyStats
from standin_client.video_out import FrameSelector, MODE_TAKEOVER


def test_backoff_schedule_and_reset():
    b = Backoff()
    assert [b.next_delay() for _ in range(7)] == [1, 2, 4, 8, 15, 15, 15]
    b.reset()
    assert b.next_delay() == 1


def test_should_resend_start():
    assert should_resend_start(True, False)
    assert not should_resend_start(False, False)
    assert not should_resend_start(True, True)


def test_state_mute_takeover_transitions():
    s = ClientState()
    seen = []
    s.subscribe(seen.append)
    assert s.toggle_muted() is True and s["muted"]
    assert s.toggle_muted() is False
    assert s.toggle_takeover() is True and s["takeover"]
    assert {"muted": True} in seen
    s.update(connection="connected", bot_state="speaking")
    s.set_connection("reconnecting")
    assert s["bot_state"] == "idle"
    with pytest.raises(ValueError):
        s.set_connection("weird")


def test_state_server_messages_and_latency():
    s = ClientState()
    s.apply_server_message({"type": "state", "state": "thinking", "muted": False, "paused": False})
    assert s["bot_state"] == "thinking"
    s.apply_server_message({"type": "metrics", "turn": 2, "stages": {"stt": 100, "llm": 300}, "eos_to_audio_ms": 900})
    assert s["stages"] == {"stt": 100, "llm": 300} and s["eos_to_audio_ms"] == 900
    s.apply_server_message({"type": "error", "message": "boom"})
    assert s["error"] == "boom"
    for ms in range(100, 1100, 100):
        s.add_latency(ms)
    assert s["last_ms"] == 1000 and s["median_ms"] == 550 and s["p90_ms"] == 900
    assert LatencyStats().median is None


class Fake:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def f(*a):
            self.calls.append((name, *a))
            return True
        return f


def test_controls_mute_gate_before_send():
    order = []
    state = ClientState()

    class Audio:
        def set_muted(self, on):
            order.append(("gate", on))

    class Conn:
        def send(self, msg):
            order.append(("send", msg))
            return True

    c = Controls(state, Conn(), Audio(), Fake())
    assert c.toggle_mute() is True
    assert order == [("gate", True), ("send", {"type": "mute", "on": True})]
    c.redisclose()
    assert order[-1] == ("send", {"type": "redisclose"})


def test_controls_start_stop():
    state, conn = ClientState(), Fake()
    c = Controls(state, conn, Fake(), Fake())
    c.start_bot()
    assert state["bot_started"] and ("start_bot",) in conn.calls
    c.stop_bot()
    assert not state["bot_started"] and ("stop_bot",) in conn.calls


def test_jitter_buffer_prebuffer_and_trim():
    jb = JitterBuffer(60, 300)
    jb.push(np.ones(1000, dtype=np.int16))
    assert not jb.pull(480).any()           # below target: silence
    jb.push(np.ones(2000, dtype=np.int16))  # 3000 >= 2880
    assert jb.pull(480).all()
    jb.push(np.ones(20000, dtype=np.int16))  # beyond 300 ms -> trimmed to target
    assert len(jb) == jb.target
    assert jb.dropped_samples > 0


def test_jitter_buffer_underrun_rebuffers():
    jb = JitterBuffer(60, 300)
    jb.push(np.ones(3000, dtype=np.int16))
    out = jb.pull(4000)
    assert out[:3000].all() and not out[3000:].any() and jb.underruns == 1
    jb.push(np.ones(500, dtype=np.int16))
    assert not jb.pull(480).any()  # rebuffering


def test_mixer_mute_is_immediate_and_sources():
    m = OutputMixer(60, 300)
    m.push_bot(np.ones(5000, dtype=np.int16))
    assert m.pull(480).all()
    m.set_muted(True)
    assert not m.pull(480).any()
    m.push_bot(np.ones(5000, dtype=np.int16))  # ignored while muted
    m.set_muted(False)
    assert not m.pull(480).any()
    m.set_source("mic")
    m.push_bot(np.ones(5000, dtype=np.int16))
    m.push_mic(np.full(5000, 2, dtype=np.int16))
    assert (m.pull(480) == 2).all()


def test_frame_selector():
    t = {"now": 0.0}
    s = FrameSelector(hold_s=2.0, now=lambda: t["now"])
    f = np.ones((2, 2, 3), dtype=np.uint8)
    assert s.current() is None                 # nothing yet
    s.push_bot(f)
    assert s.current() is None                 # not connected
    s.set_connected(True)
    assert s.current() is f
    t["now"] = 1.5
    assert s.current() is f                    # short gap: keep last frame
    t["now"] = 3.0
    assert s.current() is None                 # long gap: dark
    s.set_mode(MODE_TAKEOVER)
    s.push_bot(f)                              # ignored during takeover
    assert s.current() is None
    s.push_webcam(f)
    assert s.current() is f


def test_pcm_framer_resamples_to_20ms_frames():
    framer = PcmFramer(in_rate=44100, in_channels=2)
    pcm = (np.sin(np.arange(44100) / 20) * 8000).astype(np.int16)
    data = np.repeat(pcm, 2).tobytes()  # 1 s stereo
    frames = []
    for i in range(0, len(data), 4096):
        frames += framer.feed(data[i:i + 4096])
    assert 45 <= len(frames) <= 50
    assert all(f.samples == FRAME_SAMPLES and f.sample_rate == 48000 for f in frames)
    assert [f.pts for f in frames] == [i * FRAME_SAMPLES for i in range(len(frames))]
    assert all(str(f.time_base) == "1/48000" for f in frames)


def test_pcm_framer_48k_passthrough_chunks():
    framer = PcmFramer(48000, 1)
    frames = framer.feed(np.ones(1920, dtype=np.int16).tobytes())
    assert len(frames) == 2 and frames[0].samples == 960


def test_frame_queue_bounded_drops_oldest():
    q = FrameQueue(maxlen=3)
    frames = [silence_frame() for _ in range(5)]
    for f in frames:
        q.push(f)
    assert len(q) == 3 and q.dropped == 2
    assert q.pop() is frames[2]


async def test_loopback_track_paces_and_fills_silence():
    track = LoopbackAudioTrack()
    track.push_frames([silence_frame()])
    a = await track.recv()
    b = await track.recv()  # queue empty -> silence frame
    assert (a.pts, b.pts) == (0, FRAME_SAMPLES)
    assert b.sample_rate == 48000
    track.stop()
