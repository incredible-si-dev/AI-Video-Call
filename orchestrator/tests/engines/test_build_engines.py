import pytest

from standin.config import Config, ConfigError
from standin.engines import build_embedder, build_engines
from standin.engines.fake import DrawnAvatar, EnergyVAD, ScriptedLLM, ScriptedSTT, ToneTTS
from standin.engines.remote import RemoteEmbedder, RemoteSTT, RemoteTTS
from standin.engines.silero import SileroVAD
from standin.engines.vllm import VLLMEngine
from standin.knowledge.embedder import HashEmbedder
from standin.knowledge.sync import open_index


def make(**engines) -> Config:
    c = Config()
    for k, v in engines.items():
        setattr(c.engines, k, v)
    return c


def test_all_fake_is_default():
    e = build_engines(make())
    assert isinstance(e.vad, EnergyVAD) and isinstance(e.stt, ScriptedSTT) and isinstance(e.llm, ScriptedLLM)
    assert isinstance(e.tts, ToneTTS) and isinstance(e.avatar, DrawnAvatar)


def test_real_engines_with_default_endpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(SileroVAD, "__init__", lambda self, path: setattr(self, "path", path))  # no onnxruntime
    c = make(vad="silero", stt="faster-whisper", llm="vllm", tts="kokoro")
    c.engines.vad_model_path = str(tmp_path / "v.onnx")
    e = build_engines(c)
    assert isinstance(e.vad, SileroVAD) and e.vad.path == str(tmp_path / "v.onnx")
    assert isinstance(e.stt, RemoteSTT) and e.stt.url == "http://stt:9001/transcribe"
    assert isinstance(e.llm, VLLMEngine) and e.llm.url == "http://vllm:8000/v1/chat/completions"
    assert e.llm.model == c.llm.model
    assert isinstance(e.tts, RemoteTTS) and e.tts.engine == "kokoro" and e.tts.url == "http://tts:9002/synthesize"
    assert isinstance(e.avatar, DrawnAvatar)  # mixed real/fake works


def test_piper_and_endpoint_overrides():
    c = make(tts="piper", llm="vllm")
    c.engines.endpoints = {"tts": "http://localhost:1234/", "llm": "http://gpu:8000"}
    e = build_engines(c)
    assert e.tts.engine == "piper" and e.tts.sample_rate == 22050 and e.tts.url == "http://localhost:1234/synthesize"
    assert e.llm.url == "http://gpu:8000/v1/chat/completions"


def test_default_silero_path_resolves():
    seen = []
    orig = SileroVAD.__init__
    SileroVAD.__init__ = lambda self, path: seen.append(path)
    try:
        build_engines(make(vad="silero"))
    finally:
        SileroVAD.__init__ = orig
    assert seen[0].replace("\\", "/").endswith("/models/vad/silero/silero_vad.onnx")


@pytest.mark.parametrize("kind,name", [("vad", "webrtc"), ("stt", "whisper"), ("llm", "gpt"),
                                       ("tts", "espeak"), ("avatar", "nope")])
def test_invalid_names_raise_config_error(kind, name):
    with pytest.raises(ConfigError, match=kind):
        build_engines(make(**{kind: name}))


def test_musetalk_avatar_uses_default_endpoint(monkeypatch):
    from standin.engines.remote_avatar import RemoteAvatar

    monkeypatch.setattr(RemoteAvatar, "start", lambda self: None)  # no background loader
    e = build_engines(make(avatar="musetalk"))
    assert isinstance(e.avatar, RemoteAvatar) and e.avatar.base == "http://avatar:9004"
    assert not e.avatar.ready and e.avatar.idle_frame(0).shape == (720, 1280, 3)


def test_embedder_selection_and_open_index(tmp_path):
    assert isinstance(build_embedder(make()), HashEmbedder)
    c = make(embedder="bge-m3")
    c.engines.endpoints = {"embed": "http://localhost:1"}
    emb = build_embedder(c)
    assert isinstance(emb, RemoteEmbedder) and emb.url == "http://localhost:1/embed"
    with pytest.raises(ConfigError, match="embedder"):
        build_embedder(make(embedder="minilm"))
    c.base_dir = tmp_path
    assert open_index(c)._embedder.id == "bge-m3"
    c2 = make()
    c2.base_dir = tmp_path / "other"
    assert open_index(c2)._embedder.id.startswith("hash-")
