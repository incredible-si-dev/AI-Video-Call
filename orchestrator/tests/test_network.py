"""Public-IP networking: API token, UDP port pinning, advertised address, PC folder push."""
import asyncio
import socket

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from standin.config import ConfigError, NetworkSettings, Secrets
from standin.engines.base import Engines
from standin.engines.fake import DrawnAvatar, EnergyVAD, ScriptedLLM, ScriptedSTT, ToneTTS
from standin.knowledge.embedder import HashEmbedder
from standin.knowledge.index import KnowledgeIndex
from standin.server import Orchestrator, create_app
from standin.server import ice
from standin.server.__main__ import check_bind
from standin.tools.base import ToolRegistry

TOKEN = "s3cret-token-value-for-tests-0123456789abcd"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def engines():
    return Engines(EnergyVAD(), ScriptedSTT(["Hi"]), ScriptedLLM(["Hello."]), ToneTTS(), DrawnAvatar(size=32))


# ---------------------------------------------------------------- configuration
def test_network_settings_from_env():
    n = NetworkSettings.from_env({"STANDIN_PUBLIC_IP": "203.0.113.7", "WEBRTC_PORT_MIN": "50000",
                                  "WEBRTC_PORT_MAX": "50100", "TURN_URL": "turn:203.0.113.7:3478"})
    assert (n.public_ip, n.port_min, n.port_max, n.turn_url) == ("203.0.113.7", 50000, 50100, "turn:203.0.113.7:3478")
    assert NetworkSettings.from_env({}).port_min == 0


@pytest.mark.parametrize("env", [
    {"WEBRTC_PORT_MIN": "50000"},
    {"WEBRTC_PORT_MIN": "50100", "WEBRTC_PORT_MAX": "50000"},
    {"WEBRTC_PORT_MIN": "80", "WEBRTC_PORT_MAX": "90"},
    {"WEBRTC_PORT_MIN": "x", "WEBRTC_PORT_MAX": "50000"},
    {"STANDIN_PUBLIC_IP": "my-server"},
])
def test_bad_network_settings_are_rejected(env):
    with pytest.raises(ConfigError):
        NetworkSettings.from_env(env)


def test_secrets_never_print_the_token():
    s = Secrets.from_env({"STANDIN_API_TOKEN": TOKEN, "TURN_PASSWORD": "pw"})
    assert s.api_token == TOKEN and TOKEN not in repr(s) and "pw" not in repr(s)


def test_open_bind_needs_a_token(cfg):
    check_bind(cfg, "127.0.0.1")
    with pytest.raises(SystemExit, match="STANDIN_API_TOKEN"):
        check_bind(cfg, "0.0.0.0")
    cfg.secrets.api_token = TOKEN
    check_bind(cfg, "0.0.0.0")


# ---------------------------------------------------------------- token on the API
@pytest.fixture
async def secured(cfg):
    cfg.secrets.api_token = TOKEN
    orch = Orchestrator(cfg, engines(), ToolRegistry())
    http = TestClient(TestServer(create_app(orch)))
    await http.start_server()
    yield orch, http
    await http.close()


async def test_api_needs_the_token_but_health_and_page_do_not(secured, caplog):
    _, http = secured
    assert (await http.get("/healthz")).status == 200
    assert (await http.get("/")).status == 200
    assert (await http.get("/api/status")).status == 401
    assert (await http.get("/api/status", headers={"Authorization": "Bearer nope"})).status == 401
    assert (await http.get("/api/status", headers={"Authorization": TOKEN})).status == 401  # no "Bearer"
    assert (await http.get(f"/api/status?token={TOKEN}")).status == 401  # never in the URL
    assert (await http.post("/api/offer", json={"sdp": "x", "type": "offer"})).status == 401
    assert (await http.post("/api/pc/commit")).status == 401
    assert (await http.get("/api/status", headers=AUTH)).status == 200
    assert TOKEN not in caplog.text


# ---------------------------------------------------------------- ICE
async def _offer_answer(orch: Orchestrator, local: bool = False):
    client = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    client.addTransceiver("audio", direction="sendrecv")
    client.addTransceiver("video", direction="recvonly")
    client.createDataChannel("control")
    await client.setLocalDescription(await client.createOffer())
    answer = await orch.offer(client.localDescription.sdp, "offer", local=local)
    return client, answer


async def test_ports_are_pinned_and_the_public_ip_is_advertised(cfg):
    cfg.network = NetworkSettings(public_ip="203.0.113.7", port_min=52100, port_max=52110)
    orch = Orchestrator(cfg, engines(), ToolRegistry())
    await orch.startup()
    try:
        client, answer = await _offer_answer(orch)
        ports = ice.sdp_ports(answer["sdp"])
        assert ports and all(52100 <= p <= 52110 for p in ports)
        cands = [l for l in answer["sdp"].split("\r\n") if l.startswith("a=candidate")]
        assert cands and all(" 203.0.113.7 " in c for c in cands)
        assert "127.0.0.1" not in answer["sdp"]
        assert answer["ice_servers"] == []
        await client.close()

        # A peer on the server itself (the benchmark) gets the real addresses and still connects.
        client, answer = await _offer_answer(orch, local=True)
        assert "203.0.113.7" not in answer["sdp"]
        await client.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
        for _ in range(200):
            if client.connectionState == "connected":
                break
            await asyncio.sleep(0.05)
        assert client.connectionState == "connected"
        assert all(52100 <= p <= 52110 for p in ice.sdp_ports(orch._pc.localDescription.sdp))
        await client.close()
    finally:
        await orch.shutdown()
        ice.unpin_udp_ports()


async def test_pinned_range_exhausted_raises():
    busy = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    busy.bind(("127.0.0.1", 0))
    port = busy.getsockname()[1]
    try:
        loop = ice._PinnedLoop(asyncio.get_running_loop(), port, port)
        with pytest.raises(OSError, match="no free UDP port"):
            await loop.create_datagram_endpoint(asyncio.DatagramProtocol, local_addr=("127.0.0.1", 0))
    finally:
        busy.close()


def test_advertise_public_ip_rewrites_only_usable_host_candidates():
    sdp = "\r\n".join([
        "v=0", "m=audio 9 UDP/TLS/RTP/SAVPF 111", "c=IN IP4 172.18.0.5",
        "a=candidate:1 1 udp 2130706431 172.18.0.5 50007 typ host",
        "a=candidate:2 1 udp 2130706431 fd00::5 50008 typ host",
        "a=candidate:3 1 udp 2130706431 169.254.3.3 50009 typ host",
        "a=candidate:4 1 udp 2130706431 abcd.local 50010 typ host",
        "a=candidate:5 1 udp 1694498815 198.51.100.1 3478 typ relay raddr 0.0.0.0 rport 0",
        "a=end-of-candidates", "",
    ])
    out = ice.advertise_public_ip(sdp, "203.0.113.7")
    assert "a=candidate:1 1 udp 2130706431 203.0.113.7 50007 typ host" in out
    assert "fd00::5" not in out and "169.254.3.3" not in out and "abcd.local" not in out
    assert "198.51.100.1 3478 typ relay" in out  # relay candidates are left alone
    assert "c=IN IP4 203.0.113.7" in out and out.endswith("\r\n")


def test_turn_server_is_offered_to_both_ends(cfg):
    cfg.network = NetworkSettings(turn_url="turn:203.0.113.7:3478", turn_username="standin")
    cfg.secrets.turn_password = "pw"
    assert ice.ice_servers_json(cfg) == [{"urls": "turn:203.0.113.7:3478", "username": "standin", "credential": "pw"}]
    assert ice.ice_servers(cfg)[0].credential == "pw"


# ---------------------------------------------------------------- PC folder push
@pytest.fixture
async def pushed(cfg, tmp_path):
    cfg.secrets.api_token = TOKEN
    cfg.knowledge.enabled = True
    cfg.knowledge.max_file_mb = 0.01  # about 10 KB
    index = KnowledgeIndex(tmp_path / "index.sqlite", HashEmbedder())
    orch = Orchestrator(cfg, engines(), ToolRegistry(), index=index)
    http = TestClient(TestServer(create_app(orch)))
    await http.start_server()
    yield orch, http, index
    await http.close()


def entry(path, data, mtime=1700000000.0):
    return {"path": path, "size": len(data), "mtime": mtime}


FILES = {
    "plan.md": b"# Launch plan\nThe launch is planned for March.\n",
    "sub/notes.txt": b"Remember to update the pricing page before launch.\n",
}


async def test_push_flow_uploads_only_what_is_needed_and_indexes_it(pushed):
    orch, http, index = pushed
    manifest = {"roots": [{"name": "notes", "kind": "docs", "files": [
        *(entry(p, d) for p, d in FILES.items()),
        entry(".env", b"SECRET=1"), entry("keys/id_rsa", b"x"), entry("../escape.md", b"x"),
        entry("C:/abs.md", b"x"), entry("tool.exe", b"x"), entry("big.md", b"x" * 20000),
    ]}]}
    r = await http.post("/api/pc/manifest", json=manifest, headers=AUTH)
    assert r.status == 200
    body = await r.json()
    assert sorted(n["path"] for n in body["need"]) == sorted(FILES) and body["rejected"] == 6

    # Only files from the manifest, with the announced size, are accepted.
    assert (await http.put("/api/pc/file", params={"root": "notes", "path": ".env"}, data=b"SECRET=1",
                           headers=AUTH)).status == 400
    assert (await http.put("/api/pc/file", params={"root": "notes", "path": "plan.md"}, data=b"short",
                           headers=AUTH)).status == 409
    assert (await http.put("/api/pc/file", params={"root": "notes", "path": "big.md"}, data=b"x" * 20000,
                           headers=AUTH)).status == 413
    for path, data in FILES.items():
        r = await http.put("/api/pc/file", params={"root": "notes", "path": path}, data=data,
                           headers={**AUTH, "X-Mtime": "1700000000.0"})
        assert r.status == 200, await r.text()

    r = await http.post("/api/pc/commit", headers=AUTH)
    report = await r.json()
    assert r.status == 200 and report["added"] == 2 and not report["errors"]
    assert sorted(index.paths("pc:")) == ["pc:notes/plan.md", "pc:notes/sub/notes.txt"]
    mirror = orch._pc_mirror.dir
    assert (mirror / "notes" / "plan.md").read_bytes() == FILES["plan.md"]
    assert not (mirror / "notes" / ".env").exists()

    # Same manifest again: nothing to send.
    r = await http.post("/api/pc/manifest", json=manifest, headers=AUTH)
    assert (await r.json())["need"] == []

    # A file disappears from the PC: it leaves the mirror and the index on commit.
    manifest["roots"][0]["files"] = [entry("plan.md", FILES["plan.md"])]
    assert (await (await http.post("/api/pc/manifest", json=manifest, headers=AUTH)).json())["need"] == []
    report = await (await http.post("/api/pc/commit", headers=AUTH)).json()
    assert report["removed"] == 1 and index.paths("pc:") == ["pc:notes/plan.md"]
    assert not (mirror / "notes" / "sub").exists()

    # A changed file is asked for again.
    manifest["roots"][0]["files"] = [entry("plan.md", FILES["plan.md"], mtime=1800000000.0)]
    need = (await (await http.post("/api/pc/manifest", json=manifest, headers=AUTH)).json())["need"]
    assert need == [{"root": "notes", "path": "plan.md"}]


async def test_push_state_survives_a_restart(pushed, cfg):
    orch, http, index = pushed
    manifest = {"roots": [{"name": "notes", "kind": "docs", "files": [entry("plan.md", FILES["plan.md"])]}]}
    await http.post("/api/pc/manifest", json=manifest, headers=AUTH)
    await http.put("/api/pc/file", params={"root": "notes", "path": "plan.md"}, data=FILES["plan.md"], headers=AUTH)
    from standin.knowledge.pc_push import PcMirror

    again = PcMirror(cfg)
    assert again.receive_manifest(manifest)["need"] == []


@pytest.mark.parametrize("bad", [
    {"roots": "x"}, {"roots": [{"name": "../x", "kind": "docs", "files": []}]},
    {"roots": [{"name": "a", "kind": "binary", "files": []}]},
    {"roots": [{"name": "a", "kind": "docs", "files": []}, {"name": "a", "kind": "code", "files": []}]},
])
async def test_malformed_manifests_are_refused(pushed, bad):
    _, http, _ = pushed
    assert (await http.post("/api/pc/manifest", json=bad, headers=AUTH)).status == 400


async def test_push_is_off_in_pull_mode(pushed, cfg):
    _, http, _ = pushed
    cfg.knowledge.pc_agent.url = "http://10.0.0.2:8765"
    r = await http.post("/api/pc/manifest", json={"roots": []}, headers=AUTH)
    assert r.status == 409 and "pull" in (await r.json())["error"]
