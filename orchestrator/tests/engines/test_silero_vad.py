import numpy as np
import pytest

from standin.engines.silero import SileroVAD


class StubSession:
    def __init__(self):
        self.calls = []

    def run(self, outputs, feed):
        self.calls.append({k: np.array(v, copy=True) for k, v in feed.items()})
        state = feed["state"] + 1.0  # visible recurrent state
        return [np.array([[0.25 * len(self.calls)]], dtype=np.float32), state]


def test_signature_window_context_and_state_carry():
    s = StubSession()
    vad = SileroVAD(session=s)
    assert vad.window_samples == 512
    w1 = np.full(512, 16384, dtype=np.int16)
    w2 = np.arange(512, dtype=np.int16)
    assert (vad.speech_prob(w1), vad.speech_prob(w2)) == (0.25, 0.5)
    c1, c2 = s.calls
    assert c1["input"].shape == (1, 576) and c1["input"].dtype == np.float32
    assert c1["state"].shape == (2, 1, 128) and not c1["state"].any()
    assert c1["sr"].dtype == np.int64 and int(c1["sr"]) == 16000 and c1["sr"].shape == ()
    assert not c1["input"][0, :64].any()                    # first context is zeros
    assert np.allclose(c1["input"][0, 64:], 0.5)            # int16 scaled to [-1, 1)
    assert np.array_equal(c2["input"][0, :64], c1["input"][0, -64:])  # context carried
    assert np.all(c2["state"] == 1.0)                        # state carried


def test_reset_clears_state_and_context():
    s = StubSession()
    vad = SileroVAD(session=s)
    vad.speech_prob(np.ones(512, dtype=np.float32))
    vad.reset()
    vad.speech_prob(np.ones(512, dtype=np.float32))
    assert not s.calls[1]["state"].any() and not s.calls[1]["input"][0, :64].any()


def test_wrong_window_size_rejected():
    with pytest.raises(ValueError):
        SileroVAD(session=StubSession()).speech_prob(np.zeros(100, dtype=np.int16))


def test_missing_onnxruntime_only_fails_on_use(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "onnxruntime":
            raise ImportError("no onnxruntime")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError):
        SileroVAD("/nonexistent.onnx")
