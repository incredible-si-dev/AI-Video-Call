import numpy as np
import pytest

from tts_service.backend import KokoroBackend, PiperBackend, TTSBackend, float_to_pcm16
from tts_service.splitter import split_text


def test_sentences_become_pieces():
    assert split_text("Hello there. How are you? Fine!") == ["Hello there.", "How are you?", "Fine!"]


def test_short_text_is_one_piece_and_whitespace_normalised():
    assert split_text("  one   two\n\nthree ") == ["one two", "three"]
    assert split_text("   ") == []


def test_long_first_sentence_is_cut_at_a_comma_so_audio_starts_early():
    text = ("Well, when we looked at the numbers from last quarter and compared them with the plan, "
            "we found that the migration was running well ahead of schedule overall.")
    pieces = split_text(text, first_max=90, max_chars=200)
    assert pieces[0].endswith("with the plan,") and len(pieces[0]) <= 90
    assert " ".join(pieces) == text


def test_falls_back_to_spaces_then_hard_cut():
    words = " ".join(["word"] * 80)
    pieces = split_text(words, first_max=50, max_chars=100)
    assert all(len(p) <= 100 for p in pieces) and len(pieces[0]) <= 50
    assert " ".join(pieces) == words
    blob = "x" * 500
    assert "".join(split_text(blob, first_max=100, max_chars=100)) == blob


def test_float_to_pcm16():
    out = np.frombuffer(float_to_pcm16(np.array([0.0, 0.5, -1.0, 2.0], dtype=np.float32)), dtype="<i2")
    assert out.tolist() == [0, 16383, -32767, 32767]

    class FakeTensor:  # mimics a torch tensor on the GPU
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array([0.25], dtype=np.float32)

    assert np.frombuffer(float_to_pcm16(FakeTensor()), dtype="<i2").tolist() == [8191]


class FakeEngine:
    def __init__(self, voices, default, rate=22050):
        self._v, self.default_voice, self._rate = voices, default, rate
        self.calls = []

    def voices(self):
        return self._v

    def sample_rate(self, voice):
        return self._rate

    def stream(self, voice, speed, text):
        self.calls.append((voice, speed, text))
        yield b"\x00\x00"


def test_router_resolves_and_validates():
    k, p = FakeEngine(["af_heart", "bf_emma"], "af_heart"), FakeEngine(["lessac"], "lessac", 16000)
    t = TTSBackend(k, p, "kokoro")
    assert t.resolve(None, None) == ("kokoro", "af_heart")
    assert t.resolve("piper", None) == ("piper", "lessac")
    assert t.sample_rate("kokoro", "af_heart") == 24000 and t.sample_rate("piper", "lessac") == 16000
    with pytest.raises(ValueError):
        t.resolve("espeak", None)
    with pytest.raises(ValueError):
        t.resolve("kokoro", "lessac")
    assert list(t.stream("piper", "lessac", 1.0, "hi")) == [b"\x00\x00"] and p.calls == [("lessac", 1.0, "hi")]
    d = t.describe()
    assert d["kokoro"]["sample_rate"] == 24000 and d["piper"]["sample_rate"] == 16000
    with pytest.raises(ValueError):
        TTSBackend(None, p, "kokoro")


def test_backends_import_without_models():
    # Heavy imports are lazy: constructing the router never needs torch or piper.
    assert KokoroBackend and PiperBackend


def test_piper_discovers_voices(tmp_path):
    d = tmp_path / "en" / "en_US" / "lessac" / "medium"
    d.mkdir(parents=True)
    (d / "en_US-lessac-medium.onnx").write_bytes(b"")
    (d / "en_US-lessac-medium.onnx.json").write_text("{}")
    assert PiperBackend(str(tmp_path)).voices() == ["en_US-lessac-medium"]
