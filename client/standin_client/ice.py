"""ICE server configuration (docs/protocol.md section 1, "ICE"). Kept in one small module so the
transport stays swappable: no STUN, TURN only when configured locally or listed by the server."""
from __future__ import annotations

import logging
import socket
from typing import Any, Iterable

from aiortc import RTCConfiguration, RTCIceServer

from .settings import Settings


log = logging.getLogger(__name__)


def route_address(host: str, port: int = 443) -> str:
    """The local IPv4 address the OS would use to reach ``host`` (a UDP connect; nothing is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((host, port))
        return sock.getsockname()[0]


def restrict_ice_interfaces(spec: str, server_host: str = "") -> list[str] | None:
    """Limit ICE host candidates to the given local IPv4 addresses, by patching aioice once at start-up.

    ``spec``: "" = all adapters (no change); "auto" = the address of the route to the server;
    otherwise a comma-separated list. Returns the addresses in use, or None when unrestricted.
    A VPN adapter (such as Astrill's) otherwise gets a UDP socket too."""
    if not spec:
        return None
    if spec.lower() == "auto":
        host = server_host.rsplit(":", 1)[0] if server_host.count(":") == 1 else server_host
        addresses = [route_address(host)]
    else:
        addresses = [a.strip() for a in spec.split(",") if a.strip()]
    import aioice.ice

    def get_host_addresses(use_ipv4: bool, use_ipv6: bool) -> list[str]:
        return list(addresses) if use_ipv4 else []

    aioice.ice.get_host_addresses = get_host_addresses
    log.info("ICE restricted to local address(es): %s", ", ".join(addresses))
    return addresses


def local_ice_servers(settings: Settings) -> list[RTCIceServer]:
    """From TURN_URL / TURN_USERNAME / TURN_PASSWORD; empty when TURN_URL is empty."""
    if not settings.turn_url:
        return []
    return [RTCIceServer(
        urls=settings.turn_url,
        username=settings.turn_username or None,
        credential=settings.turn_password or None,
    )]


def parse_server_ice(raw: Any) -> list[RTCIceServer]:
    """Entries of the answer's ``ice_servers``; tolerant of ``credential`` or ``password``. Bad entries are skipped."""
    out: list[RTCIceServer] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        urls = item.get("urls", item.get("url"))
        if isinstance(urls, str):
            urls = urls.strip()
        elif isinstance(urls, list):
            urls = [u.strip() for u in urls if isinstance(u, str) and u.strip()]
        else:
            continue
        if not urls:
            continue
        username = item.get("username")
        credential = item.get("credential", item.get("password"))
        out.append(RTCIceServer(
            urls=urls,
            username=username if isinstance(username, str) and username else None,
            credential=credential if isinstance(credential, str) and credential else None,
        ))
    return out


def _key(server: RTCIceServer) -> tuple:
    urls = server.urls if isinstance(server.urls, list) else [server.urls]
    return (tuple(urls), server.username, server.credential)


def merge_ice_servers(*groups: Iterable[RTCIceServer]) -> list[RTCIceServer]:
    """Concatenate, dropping exact duplicates; earlier groups come first."""
    seen: set[tuple] = set()
    merged: list[RTCIceServer] = []
    for group in groups:
        for server in group:
            if _key(server) not in seen:
                seen.add(_key(server))
                merged.append(server)
    return merged


def build_configuration(local: Iterable[RTCIceServer], from_server: Iterable[RTCIceServer] = ()) -> RTCConfiguration:
    return RTCConfiguration(iceServers=merge_ice_servers(local, from_server))
