"""Connection settings from the client's ``.env`` file and the process environment.

The server address and the API token never live in ``config.yaml``. Real environment variables win over
the ``.env`` file. The token is kept out of ``repr()`` and is never logged or shown; only the server host
is displayed.
"""
from __future__ import annotations

import ipaddress
import os
import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional
from urllib.parse import urlsplit

ENV_SERVER_URL = "STANDIN_SERVER_URL"
ENV_API_TOKEN = "STANDIN_API_TOKEN"
ENV_TLS_CA = "STANDIN_TLS_CA"
ENV_TURN_URL = "TURN_URL"
ENV_TURN_USERNAME = "TURN_USERNAME"
ENV_TURN_PASSWORD = "TURN_PASSWORD"
ENV_AGENT_TOKEN = "PC_AGENT_TOKEN"
ENV_ICE_INTERFACES = "STANDIN_ICE_INTERFACES"

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"  # client/.env


class SettingsError(ValueError):
    """The .env / environment settings are missing or invalid."""


@dataclass(frozen=True)
class Settings:
    server_url: str                                   # no trailing slash, no path
    api_token: str = field(repr=False)
    tls_ca: str = ""                                  # path to a PEM CA file; "" = system trust store
    turn_url: str = ""
    turn_username: str = ""
    turn_password: str = field(default="", repr=False)
    agent_token: str = field(default="", repr=False)  # PC_AGENT_TOKEN (optional pull mode)
    ice_interfaces: str = ""                          # "" = all adapters, "auto", or "ip,ip" (IPv4)

    @property
    def server_host(self) -> str:
        """What the UI and logs may show about the server (never the token)."""
        parts = urlsplit(self.server_url)
        host = parts.hostname or ""
        return f"{host}:{parts.port}" if parts.port else host

    def ssl_context(self) -> Optional[ssl.SSLContext]:
        """Verifying TLS context (system trust store, plus ``tls_ca`` when set). None for local http."""
        if not self.server_url.lower().startswith("https://"):
            return None
        return ssl.create_default_context(cafile=self.tls_ca or None)


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines (``#`` comments, optional ``export``, optional quotes). Missing file = {}."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def read_env(env_path: str | Path | None = None, environ: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """The .env file overlaid by real environment variables (the environment wins)."""
    merged = parse_env_file(DEFAULT_ENV_PATH if env_path is None else env_path)
    merged.update({k: v for k, v in (os.environ if environ is None else environ).items() if v != ""})
    return merged


def settings_from_env(env: Mapping[str, str]) -> Settings:
    url = env.get(ENV_SERVER_URL, "").strip()
    token = env.get(ENV_API_TOKEN, "").strip()
    missing = [n for n, v in ((ENV_SERVER_URL, url), (ENV_API_TOKEN, token)) if not v]
    if missing:
        raise SettingsError(
            f"missing {' and '.join(missing)}: set it in client/.env (copy .env.example) or in the environment"
        )
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        raise SettingsError(f"{ENV_SERVER_URL} must look like https://host (got a value that is not a URL)")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise SettingsError(f"{ENV_SERVER_URL} must be just the scheme and host (no credentials or query)")
    if parts.path not in ("", "/"):
        raise SettingsError(f"{ENV_SERVER_URL} must not contain a path")
    if scheme == "http" and parts.hostname.lower() not in LOCAL_HOSTS:
        raise SettingsError(
            f"{ENV_SERVER_URL} must use https:// (plain http is only allowed for 127.0.0.1 / localhost)"
        )
    ca = env.get(ENV_TLS_CA, "").strip()
    if ca and not Path(ca).is_file():
        raise SettingsError(f"{ENV_TLS_CA}: {ca!r} is not a file")
    turn_url = env.get(ENV_TURN_URL, "").strip()
    if turn_url and turn_url.split(":", 1)[0].lower() not in ("turn", "turns"):
        raise SettingsError(f"{ENV_TURN_URL} must start with turn: or turns:")
    ifaces = env.get(ENV_ICE_INTERFACES, "").strip()
    if ifaces and ifaces.lower() != "auto":
        for item in ifaces.split(","):
            try:
                ipaddress.IPv4Address(item.strip())
            except ValueError:
                raise SettingsError(
                    f"{ENV_ICE_INTERFACES} must be 'auto' or a comma-separated list of local IPv4 addresses"
                ) from None
    return Settings(
        server_url=f"{scheme}://{parts.netloc}",
        api_token=token,
        tls_ca=ca,
        turn_url=turn_url,
        turn_username=env.get(ENV_TURN_USERNAME, "").strip(),
        turn_password=env.get(ENV_TURN_PASSWORD, "").strip(),
        agent_token=env.get(ENV_AGENT_TOKEN, "").strip(),
        ice_interfaces="auto" if ifaces.lower() == "auto" else ",".join(i.strip() for i in ifaces.split(",")) if ifaces else "",
    )


def load_settings(env_path: str | Path | None = None, environ: Optional[Mapping[str, str]] = None) -> Settings:
    return settings_from_env(read_env(env_path, environ))
