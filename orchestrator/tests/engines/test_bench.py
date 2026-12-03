"""The latency benchmark against the real server app (fake engines) over real WebRTC."""
import asyncio
import wave

import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from standin import bench
from standin.engines.base import Engines
from standin.engines.fake import DrawnAvatar, EnergyVAD, ScriptedLLM, ScriptedSTT, ToneTTS, speech_like
from standin.server import Orchestrator, create_app
from standin.tools.base import ToolRegistry


@pytest.fixture
async def live(cfg):
    engines = Engines(
        EnergyVAD(), ScriptedSTT(["What shipped this week?", "Any blockers?"]),
        ScriptedLLM(["We shipped the login page.", "No blockers right now."]),
        ToneTTS(word_ms=40, gap_ms=10), DrawnAvatar(size=64),
    )
    orch = Orchestrator(cfg, engines, ToolRegistry())
    server = TestServer(create_app(orch))
    await server.start_server()
    yield orch, str(server.make_url("")).rstrip("/")
    await server.close()


def write_wav(path, pcm16k):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm16k.astype("<i2").tobytes())


async def test_bench_measures_each_turn_and_ends_the_call(live):
    orch, url = live
    qs = [bench.Question("a", speech_like(0.8, seed=1)), bench.Question("b", speech_like(0.8, seed=2))]
    report = await bench.run_bench(url, qs, turn_timeout_s=20)
    s = report.summary()
    assert s["turns"] == s["answered"] == 2 and not s["failed"], report.render_text()
    first, second = report.turns
    assert first.heard == "What shipped this week?" and first.reply == "We shipped the login page."
    assert second.reply == "No blockers right now."
    for t in report.turns:
        # Includes the real 600 ms end-of-turn silence; fake engines add little on top.
        assert 450 <= t.client_ms <= 4000, t
        assert t.stages.get("vad_wait") and t.server_eos_to_audio_ms is not None
        assert abs(t.client_ms - t.server_eos_to_audio_ms) < 600  # same event, two clocks
    assert s["within_target"] == 2 and report.opening_ms is not None
    assert report.video_fps and report.video_fps > 15
    # The client figures reached the server, and the call was wrapped up.
    await asyncio.sleep(0.2)
    assert orch.last_call is not None
    assert orch.last_call.delivered == [] and orch.session.test is True  # marked as a test call
    text = report.render_text()
    assert "median" in text and "p90" in text and "fps" in text


async def test_bench_cli_with_wav_folder(live, tmp_path):
    _, url = live
    folder = tmp_path / "q"
    folder.mkdir()
    write_wav(folder / "01.wav", speech_like(0.8, seed=3))
    out = tmp_path / "report.json"
    code = await asyncio.to_thread(bench.main, ["--url", url, "--wav-dir", str(folder), "--out", str(out),
                                                "--turn-timeout-s", "20"])
    assert code == 0
    import json
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"]["answered"] == 1 and data["turns"][0]["label"] == "01"


async def test_unanswered_question_is_reported_not_raised(live):
    orch, url = live
    silence = bench.Question("silent", np.zeros(8000, dtype=np.int16))
    report = await bench.run_bench(url, [silence], turn_timeout_s=2)
    assert report.turns[0].error and "end of the question" in report.turns[0].error
    assert report.summary()["failed"] == ["silent"]


def test_read_wav_resamples_and_downmixes(tmp_path):
    path = tmp_path / "s.wav"
    stereo = np.stack([np.full(4800, 1000), np.full(4800, 3000)], axis=1).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(stereo.tobytes())
    pcm = bench.read_wav(path)
    assert len(pcm) == 1600 and abs(int(pcm[800]) - 2000) <= 1


async def test_questions_from_text_use_the_tts_service(audio_server, tmp_path):
    audio_server.tts_rate = "24000"
    audio_server.tts_chunks = [np.full(2400, 900, dtype=np.int16).tobytes()]
    path = tmp_path / "q.txt"
    path.write_text("# comment\nWhat shipped?\n\nAny blockers?\n", encoding="utf-8")
    qs = await bench.questions_from_text(path, audio_server.url, "kokoro")
    assert [q.text for q in qs] == ["What shipped?", "Any blockers?"]
    assert len(qs[0].pcm16k) == 1600  # 100 ms at 24 kHz -> 16 kHz
