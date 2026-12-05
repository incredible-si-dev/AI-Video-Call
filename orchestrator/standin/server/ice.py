"""WebRTC networking for a server reached on its public IP (docs/network.md).

* ``pin_udp_ports`` keeps every ICE host socket inside WEBRTC_PORT_MIN..MAX, so the
  firewall and Docker only need to open that UDP range. aiortc has no option for
  this; aioice binds ``(address, 0)`` in ``Connection.get_component_candidates``.
  We give that module a view of asyncio whose loop picks a port from the range
  instead of 0. Everything else in aioice is untouched, and the tests check the
  ports that actually appear in the SDP, so an aioice upgrade that changes this
  is caught.
* ``advertise_public_ip`` rewrites the host candidates in our answer to the
  public address: inside Docker the sockets see the container's own address, and
  Docker publishes the same port numbers 1:1 on the public IP.
* ``ice_servers`` gives the optional TURN server (coturn, if added later) to both ends.
"""
from __future__ import annotations

import asyncio
import ipaddress
import random
import re
from typing import Any

import aioice.ice as _aioice_ice
from aiortc import RTCIceServer

from ..config import Config

_range: tuple[int, int] | None = None


class _PinnedLoop:
    def __init__(self, loop: asyncio.AbstractEventLoop, lo: int, hi: int):
        self._loop, self._lo, self._hi = loop, lo, hi

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loop, name)

    async def create_datagram_endpoint(self, protocol_factory, local_addr=None, **kw):
        if not local_addr or local_addr[1] != 0:
            return await self._loop.create_datagram_endpoint(protocol_factory, local_addr=local_addr, **kw)
        ports = list(range(self._lo, self._hi + 1))
        start = random.randrange(len(ports))  # spread calls and reconnects across the range
        last: OSError | None = None
        for port in ports[start:] + ports[:start]:
            try:
                return await self._loop.create_datagram_endpoint(
                    protocol_factory, local_addr=(local_addr[0], port), **kw)
            except OSError as exc:  # in use: try the next one
                last = exc
        raise OSError(f"no free UDP port in {self._lo}-{self._hi} for {local_addr[0]}") from last


class _PinnedAsyncio:
    """Stands in for the ``asyncio`` module inside aioice.ice."""

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    @staticmethod
    def get_running_loop() -> Any:
        loop = asyncio.get_running_loop()
        return _PinnedLoop(loop, *_range) if _range else loop


def pin_udp_ports(lo: int, hi: int) -> None:
    global _range
    if not (1024 <= lo <= hi <= 65535):
        raise ValueError(f"bad UDP port range {lo}-{hi}")
    _range = (lo, hi)
    _aioice_ice.asyncio = _PinnedAsyncio()  # type: ignore[attr-defined]


def unpin_udp_ports() -> None:
    global _range
    _range = None
    _aioice_ice.asyncio = asyncio  # type: ignore[attr-defined]


_CANDIDATE = re.compile(
    r"^(a=candidate:\S+ \d+ \S+ \d+ )(\S+)( \d+ typ host)(.*)$", re.IGNORECASE)


def advertise_public_ip(sdp: str, public_ip: str) -> str:
    """Point our host candidates (and the default c= address) at ``public_ip``.

    Candidates of the other IP family and link-local ones are dropped: the client
    could never reach them through the public address. (aioice never gathers loopback.)"""
    want_v6 = ipaddress.ip_address(public_ip).version == 6
    out = []
    for line in sdp.split("\r\n"):
        m = _CANDIDATE.match(line)
        if m:
            try:
                addr = ipaddress.ip_address(m.group(2))
            except ValueError:  # an mDNS name: not ours to advertise
                continue
            if (addr.version == 6) != want_v6 or addr.is_link_local:
                continue
            line = f"{m.group(1)}{public_ip}{m.group(3)}{m.group(4)}"
        elif line.startswith("c=IN IP"):
            line = f"c=IN IP{'6' if want_v6 else '4'} {public_ip}"
        out.append(line)
    return "\r\n".join(out)


def ice_servers(cfg: Config) -> list[RTCIceServer]:
    n = cfg.network
    if not n.turn_url:
        return []
    return [RTCIceServer(urls=n.turn_url, username=n.turn_username or None,
                         credential=cfg.secrets.turn_password or None)]


def ice_servers_json(cfg: Config) -> list[dict[str, Any]]:
    out = []
    for s in ice_servers(cfg):
        item: dict[str, Any] = {"urls": s.urls}
        if s.username:
            item["username"] = s.username
        if s.credential:
            item["credential"] = s.credential
        out.append(item)
    return out


def sdp_ports(sdp: str) -> list[int]:
    """Ports of the host candidates in an SDP (used by tests and the status page)."""
    return [int(m.group(3).split()[0]) for line in sdp.split("\r\n")
            if (m := _CANDIDATE.match(line))]
