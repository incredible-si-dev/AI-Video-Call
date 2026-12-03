from __future__ import annotations

from ..config import Config, ConfigError
from ..knowledge.embedder import Embedder
from .base import Engines

DEFAULT_ENDPOINTS = {
    "llm": "http://vllm:8000",
    "stt": "http://stt:9001",
    "tts": "http://tts:9002",
    "embed": "http://embed:9003",
    "avatar": "http://avatar:9004",
}


def _endpoint(cfg: Config, kind: str) -> str:
    return cfg.engines.endpoints.get(kind) or DEFAULT_ENDPOINTS[kind]


def _unknown(kind: str, name: str, valid: str) -> ConfigError:
    return ConfigError(f"engines.{kind}: unknown engine {name!r}; valid: {valid}")


def build_engines(cfg: Config) -> Engines:
    """Create the engines named in the config. Real and fake engines can be mixed
    freely; an unknown name is an error rather than a silent fallback. The real
    ones are thin clients to their containers (the VAD runs in process)."""
    from . import fake

    e = cfg.engines
    if e.vad == "fake":
        vad = fake.EnergyVAD()
    elif e.vad == "silero":
        from .silero import SileroVAD

        vad = SileroVAD(str(cfg.path(e.vad_model_path)))
    else:
        raise _unknown("vad", e.vad, "fake, silero")

    if e.stt == "fake":
        stt = fake.ScriptedSTT()
    elif e.stt == "faster-whisper":
        from .remote import RemoteSTT

        stt = RemoteSTT(_endpoint(cfg, "stt"))
    else:
        raise _unknown("stt", e.stt, "fake, faster-whisper")

    if e.llm == "fake":
        llm = fake.ScriptedLLM(token_delay=0.02)
    elif e.llm == "vllm":
        from .vllm import VLLMEngine

        llm = VLLMEngine.from_config(cfg, _endpoint(cfg, "llm"))
    else:
        raise _unknown("llm", e.llm, "fake, vllm")

    if e.tts == "fake":
        tts = fake.ToneTTS(chunk_delay=0.01)
    elif e.tts in ("kokoro", "piper"):
        from .remote import RemoteTTS

        tts = RemoteTTS(_endpoint(cfg, "tts"), engine=e.tts)
    else:
        raise _unknown("tts", e.tts, "fake, kokoro, piper")

    if e.avatar == "fake":
        avatar = fake.DrawnAvatar()
    elif e.avatar == "musetalk":
        from .remote_avatar import RemoteAvatar

        avatar = RemoteAvatar(_endpoint(cfg, "avatar"))
    else:
        raise _unknown("avatar", e.avatar, "fake, musetalk")

    return Engines(vad=vad, stt=stt, llm=llm, tts=tts, avatar=avatar)


def build_embedder(cfg: Config) -> Embedder:
    name = cfg.engines.embedder
    if name == "fake":
        from ..knowledge.embedder import HashEmbedder

        return HashEmbedder()
    if name == "bge-m3":
        from .remote import RemoteEmbedder

        return RemoteEmbedder(_endpoint(cfg, "embed"))
    raise _unknown("embedder", name, "fake, bge-m3")
