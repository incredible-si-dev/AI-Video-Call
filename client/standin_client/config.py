"""Client configuration: dataclasses plus a strict YAML loader (unknown keys are an error)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml


class ConfigError(ValueError):
    """The config file is malformed."""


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
class PcSyncConfig:
    """Push sync of the PC folders to the server (docs/protocol.md section 3)."""

    enabled: bool = True
    interval_minutes: int = 30   # 0 = only when the "Sync PC folders" button is pressed
    max_file_mb: float = 2
    roots: list[RootConfig] = field(default_factory=list)


@dataclass
class FileAgentConfig:
    """Optional read-only pull mode. In the YAML only enabled/host/port are accepted; the folders and the
    size limit are those of ``pc_sync`` (copied in by ``config_from_dict``) and the token is the
    ``PC_AGENT_TOKEN`` setting. The extra fields exist so the agent can be built from this one object."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = ""
    max_file_mb: float = 2
    roots: list[RootConfig] = field(default_factory=list)


_FILE_AGENT_YAML_KEYS = ("enabled", "host", "port")


@dataclass
class ClientConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    takeover: TakeoverConfig = field(default_factory=TakeoverConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    pc_sync: PcSyncConfig = field(default_factory=PcSyncConfig)
    file_agent: FileAgentConfig = field(default_factory=FileAgentConfig)


_SECTIONS = {
    "audio": AudioConfig,
    "video": VideoConfig,
    "takeover": TakeoverConfig,
    "hotkeys": HotkeysConfig,
    "pc_sync": PcSyncConfig,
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
    if cls is FileAgentConfig:
        moved = sorted(set(data) & {"roots", "max_file_mb", "token"})
        if moved:
            raise ConfigError(
                f"{where}.{moved[0]} is no longer set here: the folders and size limit are under pc_sync, "
                "and the agent token is PC_AGENT_TOKEN in .env"
            )
        known = set(_FILE_AGENT_YAML_KEYS)
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {', '.join(map(str, unknown))}")
    instance = cls()
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if f.name not in known:
            continue
        if cls in (FileAgentConfig, PcSyncConfig) and f.name == "roots":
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
    if "server" in data:
        raise ConfigError(
            "'server' is no longer a config section: the server address and the API token now come from "
            "the .env file (STANDIN_SERVER_URL, STANDIN_API_TOKEN). Remove server.url from the config "
            "and copy .env.example to .env"
        )
    unknown = sorted(set(data) - set(_SECTIONS))
    if unknown:
        raise ConfigError(f"unknown key(s) at top level: {', '.join(map(str, unknown))}")
    cfg = ClientConfig()
    for name, cls in _SECTIONS.items():
        if name in data:
            setattr(cfg, name, _build(cls, data[name], name))
    cfg.file_agent.roots = list(cfg.pc_sync.roots)
    cfg.file_agent.max_file_mb = cfg.pc_sync.max_file_mb
    return cfg


def load_config(path: str | Path) -> ClientConfig:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    return config_from_dict(data)
