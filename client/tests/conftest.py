import pytest


@pytest.fixture(autouse=True)
def ice_loopback_only(monkeypatch):
    """Real peer connections in the tests use loopback only. With a VPN adapter present (e.g. Astrill),
    aioice's sockets on every adapter made the Windows proactor loop hang in loop.close()."""
    import aioice.ice

    monkeypatch.setattr(aioice.ice, "get_host_addresses", lambda use_ipv4, use_ipv6: ["127.0.0.1"] if use_ipv4 else [])
