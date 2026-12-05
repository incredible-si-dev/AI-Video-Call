"""Configuration: ``config/bot.yaml`` holds behaviour, ``.env`` holds secrets only.

Unknown keys are rejected so a typo cannot silently fall back to a default.
There is deliberately no key that switches the AI disclosure off.
"""
from __future__ import annotations

import os
import types
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class OwnerConfig:
    name: str = "the person I'm standing in for"


@dataclass
class BlockedTopic:
    name: str = ""
    keywords: list[str] = field(default_factory=list)


@dataclass
class BotConfig:
    name: str = "the stand-in"
    opening_line: str = "Hi everyone."
    language: str = "en"
    persona_file: str = "system_prompt.md"
    style_examples_file: str = "style_examples.md"
    blocked_topics: list[BlockedTopic] = field(default_factory=list)


@dataclass
class EnginesConfig:
    vad: str = "fake"
    stt: str = "fake"
    llm: str = "fake"
    tts: str = "fake"
    avatar: str = "fake"
    embedder: str = "fake"
    # Silero VAD ONNX file (the VAD runs inside the orchestrator process).
    vad_model_path: str = "/models/vad/silero/silero_vad.onnx"
    # Base URLs of the model containers, keyed by engine kind (used from M1 on).
    endpoints: dict[str, str] = field(default_factory=dict)


@dataclass
class TurnConfig:
    vad_threshold: float = 0.5
    min_speech_ms: int = 200
    end_silence_ms: int = 600
    pre_roll_ms: int = 300
    max_turn_s: float = 30.0
    barge_in: bool = True
    # Echo gate: once the bot's own voice has been seen coming back through the
    # call, speech only counts as an interruption if it does not match that voice.
    echo_check_ms: int = 400
    echo_threshold: float = 0.55
    echo_max_delay_ms: int = 1500
    echo_tail_ms: int = 1500


@dataclass
class LookupConfig:
    first_filler_s: float = 1.5
    second_filler_s: float = 5.0
    give_up_s: float = 10.0
    max_tool_rounds: int = 3
    fillers: dict[str, str] = field(
        default_factory=lambda: {
            "web": "Give me a sec, I'm looking that up.",
            "docs": "Give me a sec, I'm checking {owner}'s notes.",
            "code": "One moment, I'm checking the code.",
            "memory": "Hang on, I'm checking past conversations.",
        }
    )
    second_line: str = "Still here, the connection's fine. This is just taking a bit longer."
    give_up_line: str = "I couldn't find that quickly enough, so {owner} will follow up with you on it."


@dataclass
class LLMConfig:
    model: str = "qwen3-32b-awq"  # must equal the --served-model-name given to vLLM
    temperature: float = 0.6
    max_tokens: int = 220
    # Recent turns kept verbatim; older ones are folded into a rolling summary.
    recent_chars: int = 6000


@dataclass
class WebSearchConfig:
    enabled: bool = True
    searxng_url: str = "http://searxng:8080"
    timeout_s: float = 4.0
    max_results: int = 4


@dataclass
class ServerFolder:
    path: str = ""
    kind: str = "docs"  # code | docs | chat
    name: str = ""


@dataclass
class GithubConfig:
    repos: list[str] = field(default_factory=list)  # "owner/name"


@dataclass
class PcAgentConfig:
    url: str = ""  # pull mode only (private network); empty = the client pushes (docs/protocol.md section 3)
    timeout_s: float = 20.0


@dataclass
class KnowledgeConfig:
    enabled: bool = True
    data_dir: str = "data/knowledge"
    min_score: float = 0.3
    max_hits: int = 4
    sync_interval_minutes: int = 0  # 0 = only when the sync command is run
    max_file_mb: float = 2.0
    github: GithubConfig = field(default_factory=GithubConfig)
    pc_agent: PcAgentConfig = field(default_factory=PcAgentConfig)
    server_folders: list[ServerFolder] = field(default_factory=list)
    # Names the owner goes by in chat exports; everyone else's messages are private.
    owner_names: list[str] = field(default_factory=list)


@dataclass
class TelegramConfig:
    enabled: bool = False
    chat_id: str = ""


@dataclass
class EmailConfig:
    enabled: bool = False
    to: str = ""
    sender: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""


@dataclass
class PostCallConfig:
    save_transcript: bool = True
    calls_dir: str = "data/calls"
    retention_days: int = 0  # 0 = keep
    add_to_memory: bool = True
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    email: EmailConfig = field(default_factory=EmailConfig)


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    reconnect_grace_s: float = 60.0
    log_dir: str = "data/logs"


@dataclass
class Secrets:
    telegram_bot_token: str = ""
    smtp_password: str = ""
    github_token: str = ""
    pc_agent_token: str = ""
    api_token: str = ""  # STANDIN_API_TOKEN: required on every /api/* request
    turn_password: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Secrets":
        return cls(
            telegram_bot_token=env.get("TELEGRAM_BOT_TOKEN", ""),
            smtp_password=env.get("SMTP_PASSWORD", ""),
            github_token=env.get("GITHUB_TOKEN", ""),
            pc_agent_token=env.get("PC_AGENT_TOKEN", ""),
            api_token=env.get("STANDIN_API_TOKEN", ""),
            turn_password=env.get("TURN_PASSWORD", ""),
        )

    def __repr__(self) -> str:  # never print secret values
        return "Secrets(" + ", ".join(f"{f.name}={'set' if getattr(self, f.name) else 'empty'}" for f in fields(self)) + ")"


@dataclass
class NetworkSettings:
    """Deployment networking, from the environment (.env), not bot.yaml.

    The client reaches the server's public IP: HTTPS via Caddy, WebRTC media on a
    fixed UDP range that Docker publishes 1:1. See docs/network.md."""

    public_ip: str = ""  # STANDIN_PUBLIC_IP: advertised in place of the container's own address
    port_min: int = 0  # WEBRTC_PORT_MIN / WEBRTC_PORT_MAX: 0 = any port (local development)
    port_max: int = 0
    turn_url: str = ""  # TURN_URL, e.g. "turn:203.0.113.7:3478" (optional, for later)
    turn_username: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "NetworkSettings":
        def port(key: str) -> int:
            raw = env.get(key, "").strip()
            if not raw:
                return 0
            if not raw.isdigit() or not 1024 <= int(raw) <= 65535:
                raise ConfigError(f"{key} must be a port number between 1024 and 65535, got {raw!r}")
            return int(raw)

        out = cls(
            public_ip=env.get("STANDIN_PUBLIC_IP", "").strip(),
            port_min=port("WEBRTC_PORT_MIN"),
            port_max=port("WEBRTC_PORT_MAX"),
            turn_url=env.get("TURN_URL", "").strip(),
            turn_username=env.get("TURN_USERNAME", "").strip(),
        )
        if bool(out.port_min) != bool(out.port_max) or out.port_min > out.port_max:
            raise ConfigError("WEBRTC_PORT_MIN and WEBRTC_PORT_MAX must both be set, with MIN <= MAX")
        if out.public_ip:
            import ipaddress

            try:
                ipaddress.ip_address(out.public_ip)
            except ValueError:
                raise ConfigError(f"STANDIN_PUBLIC_IP must be an IP address, got {out.public_ip!r}") from None
        return out


@dataclass
class Config:
    owner: OwnerConfig = field(default_factory=OwnerConfig)
    bot: BotConfig = field(default_factory=BotConfig)
    engines: EnginesConfig = field(default_factory=EnginesConfig)
    turns: TurnConfig = field(default_factory=TurnConfig)
    lookup: LookupConfig = field(default_factory=LookupConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    web_search: WebSearchConfig = field(default_factory=WebSearchConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    postcall: PostCallConfig = field(default_factory=PostCallConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # Not read from YAML.
    secrets: Secrets = field(default_factory=Secrets)
    network: NetworkSettings = field(default_factory=NetworkSettings)
    config_dir: Path = field(default_factory=Path.cwd)
    base_dir: Path = field(default_factory=Path.cwd)

    def path(self, value: str) -> Path:
        """Resolve a data path from the config relative to the project root."""
        p = Path(value)
        return p if p.is_absolute() else self.base_dir / p

    def read_config_text(self, filename: str) -> str:
        p = Path(filename)
        if not p.is_absolute():
            p = self.config_dir / p
        return p.read_text(encoding="utf-8") if p.is_file() else ""


_INTERNAL = {"secrets", "network", "config_dir", "base_dir"}


def _build(cls: type, data: Any, where: str) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)} - (_INTERNAL if cls is Config else set())
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(known)}")
    return cls(**{k: _coerce(hints[k], v, f"{where}.{k}") for k, v in data.items()})


def _coerce(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    if is_dataclass(tp):
        return _build(tp, value, where)
    if origin is list:
        (item,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list")
        return [_coerce(item, v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where}: expected a mapping")
        return {str(k): v for k, v in value.items()}
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if tp in (str, int, float, bool) and not isinstance(value, tp):
        raise ConfigError(f"{where}: expected {tp.__name__}, got {value!r}")
    if tp is int and isinstance(value, bool):
        raise ConfigError(f"{where}: expected int, got {value!r}")
    return value


def load_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE file. Values already in the environment win."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def load_config(
    config_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load ``bot.yaml`` and secrets. With no path, built-in defaults are used."""
    if config_path is None:
        cfg = Config()
        base = Path.cwd()
        cfg.config_dir = base / "config"
    else:
        config_path = Path(config_path).resolve()
        if not config_path.is_file():
            raise ConfigError(f"config file not found: {config_path}")
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        cfg = _build(Config, data, "config")
        cfg.config_dir = config_path.parent
        base = config_path.parent.parent
    cfg.base_dir = base
    if env is None:
        merged = load_dotenv(base / ".env")
        merged.update(os.environ)
        env = merged
    cfg.secrets = Secrets.from_env(env)
    cfg.network = NetworkSettings.from_env(env)
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    lk = cfg.lookup
    if not (0 < lk.first_filler_s < lk.second_filler_s < lk.give_up_s):
        raise ConfigError("lookup: need 0 < first_filler_s < second_filler_s < give_up_s")
    for folder in cfg.knowledge.server_folders:
        if folder.kind not in ("code", "docs", "chat"):
            raise ConfigError(f"knowledge.server_folders: kind must be code, docs or chat, got {folder.kind!r}")
    for repo in cfg.knowledge.github.repos:
        if repo.count("/") != 1 or repo.startswith("/") or repo.endswith("/"):
            raise ConfigError(f"knowledge.github.repos: expected 'owner/name', got {repo!r}")
