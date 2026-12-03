"""Client configuration: dataclasses plus a strict YAML loader (unknown keys are an error)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml


class ConfigError(ValueError):
    """The config file is malformed."""


@dataclass
class ServerConfig:
    url: str = "http://127.0.0.1:8080"


@dataclass
class AudioConfig:
    capture_device: str = ""            # substring of the speaker to loop back; "" = default output
    output_device: str = "CABLE Input"  # where the bot's voice is played (VB-Cable)
    jitter_target_ms: int = 60
    jitter_max_ms: int = 300


@dataclass
class VideoConfig:
    width: int = 1280
    height: int = 720
    fps: int = 25


@dataclass
class TakeoverConfig:
    mic_device: str = ""                 # substring of the real microphone; "" = none (silence)
    webcam_index: Optional[int] = None   # OpenCV index of the real webcam; None = none (dark frame)


@dataclass
class HotkeysConfig:
    mute: str = "<ctrl>+<alt>+m"
    takeover: str = "<ctrl>+<alt>+t"
    redisclose: str = "<ctrl>+<alt>+d"


@dataclass
class RootConfig:
    name: str = ""
    path: str = ""
    kind: str = "docs"   # code | docs | chat


@dataclass
class FileAgentConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = ""
    max_file_mb: float = 2
    roots: list[RootConfig] = field(default_factory=list)


@dataclass
class ClientConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    takeover: TakeoverConfig = field(default_factory=TakeoverConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    file_agent: FileAgentConfig = field(default_factory=FileAgentConfig)


_SECTIONS = {
    "server": ServerConfig,
    "audio": AudioConfig,
    "video": VideoConfig,
    "takeover": TakeoverConfig,
    "hotkeys": HotkeysConfig,
    "file_agent": FileAgentConfig,
}


def _check_scalar(where: str, name: str, default: Any, value: Any) -> Any:
    if default is None:  # Optional[int]
        if value is None or (isinstance(value, int) and not isinstance(value, bool)):
            return value
        raise ConfigError(f"{where}.{name}: expected an integer or null, got {value!r}")
    expected = type(default)
    if expected is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif expected is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif isinstance(value, expected):
        return value
    raise ConfigError(f"{where}.{name}: expected {expected.__name__}, got {value!r}")


def _build(cls: type, data: Any, where: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {', '.join(map(str, unknown))}")
    instance = cls()
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if cls is FileAgentConfig and f.name == "roots":
            if value is None:
                value = []
            if not isinstance(value, list):
                raise ConfigError(f"{where}.roots: expected a list")
            instance.roots = [_build(RootConfig, r, f"{where}.roots[{i}]") for i, r in enumerate(value)]
            continue
        default = getattr(instance, f.name)
        setattr(instance, f.name, _check_scalar(where, f.name, default, value))
    return instance


def config_from_dict(data: Any) -> ClientConfig:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError("top level of the config must be a mapping")
    unknown = sorted(set(data) - set(_SECTIONS))
    if unknown:
        raise ConfigError(f"unknown key(s) at top level: {', '.join(map(str, unknown))}")
    cfg = ClientConfig()
    for name, cls in _SECTIONS.items():
        if name in data:
            setattr(cfg, name, _build(cls, data[name], name))
    return cfg


def load_config(path: str | Path) -> ClientConfig:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    return config_from_dict(data)
