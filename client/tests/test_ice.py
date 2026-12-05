from aiortc import RTCIceServer

from standin_client.connection import Connection
from standin_client.ice import build_configuration, local_ice_servers, merge_ice_servers, parse_server_ice
from standin_client.settings import settings_from_env
from standin_client.state import ClientState

BASE = {"STANDIN_SERVER_URL": "https://203.0.113.7", "STANDIN_API_TOKEN": "t"}


def test_no_turn_means_no_ice_servers():
    assert local_ice_servers(settings_from_env(BASE)) == []
    assert build_configuration([]).iceServers == []


def test_local_turn():
    s = settings_from_env({**BASE, "TURN_URL": "turn:h:3478", "TURN_USERNAME": "u", "TURN_PASSWORD": "p"})
    [srv] = local_ice_servers(s)
    assert (srv.urls, srv.username, srv.credential) == ("turn:h:3478", "u", "p")


def test_parse_server_list_is_tolerant():
    got = parse_server_ice([
        {"urls": ["turn:a:1", "turns:a:2"], "username": "u", "credential": "c"},
        {"urls": "turn:b:1", "username": "u2", "password": "p2"},
        {"urls": ""}, {"nourls": 1}, "junk", None,
    ])
    assert [g.urls for g in got] == [["turn:a:1", "turns:a:2"], "turn:b:1"]
    assert got[1].credential == "p2"
    assert parse_server_ice(None) == [] and parse_server_ice({}) == []


def test_merge_drops_duplicates_keeps_order():
    a = RTCIceServer(urls="turn:a", username="u", credential="c")
    dup = RTCIceServer(urls="turn:a", username="u", credential="c")
    b = RTCIceServer(urls="turn:b")
    assert merge_ice_servers([a], [dup, b]) == [a, b]
    assert build_configuration([a], [dup, b]).iceServers == [a, b]


def test_connection_uses_local_and_server_ice_on_next_connect():
    local = [RTCIceServer(urls="turn:local")]
    conn = Connection("http://127.0.0.1:1", ClientState(), ice_servers=local)
    assert [s.urls for s in conn.ice_servers()] == ["turn:local"]
    conn._server_ice = parse_server_ice([{"urls": "turn:srv", "username": "u", "credential": "c"}])
    assert [s.urls for s in conn.ice_servers()] == ["turn:local", "turn:srv"]


def test_ice_interfaces_setting_and_restriction(monkeypatch):
    import aioice.ice
    import pytest

    from standin_client.ice import restrict_ice_interfaces
    from standin_client.settings import SettingsError

    assert settings_from_env(BASE).ice_interfaces == ""
    assert settings_from_env({**BASE, "STANDIN_ICE_INTERFACES": "AUTO"}).ice_interfaces == "auto"
    assert settings_from_env({**BASE, "STANDIN_ICE_INTERFACES": "10.0.0.2, 192.168.1.5"}).ice_interfaces == "10.0.0.2,192.168.1.5"
    for bad in ("eth0", "10.0.0.2,nope", "::1"):
        with pytest.raises(SettingsError, match="ICE_INTERFACES"):
            settings_from_env({**BASE, "STANDIN_ICE_INTERFACES": bad})

    monkeypatch.setattr(aioice.ice, "get_host_addresses", aioice.ice.get_host_addresses)  # restored afterwards
    assert restrict_ice_interfaces("") is None
    assert restrict_ice_interfaces("192.168.1.5,10.0.0.2") == ["192.168.1.5", "10.0.0.2"]
    assert aioice.ice.get_host_addresses(True, False) == ["192.168.1.5", "10.0.0.2"]
    assert aioice.ice.get_host_addresses(False, True) == []
    assert restrict_ice_interfaces("auto", "127.0.0.1:8080") == ["127.0.0.1"]
