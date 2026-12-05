"""Bearer token on /api/offer, TLS verification with a custom CA, 401 handling and log hygiene."""
import asyncio
import datetime
import ipaddress
import logging
import ssl

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from aiortc import RTCPeerConnection, RTCSessionDescription
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from standin_client.api import REJECTED_MESSAGE, ServerAccess
from standin_client.connection import Connection
from standin_client.settings import settings_from_env
from standin_client.state import ClientState

TOKEN = "super-secret-token-xyz"


def make_ca_and_server_cert(tmp_path):
    """A throwaway CA and a server certificate for 127.0.0.1 signed by it. Returns (ca_pem, cert_pem, key_pem)."""
    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test ca")])
    ca = (
        x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=False, data_encipherment=False,
            key_agreement=False, key_cert_sign=True, crl_sign=True, encipher_only=False, decipher_only=False,
        ), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (
        x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
        .issuer_name(ca_name).public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    paths = []
    for name, data in (
        ("ca.pem", ca.public_bytes(pem)),
        ("server.pem", cert.public_bytes(pem)),
        ("server.key", key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())),
    ):
        p = tmp_path / name
        p.write_bytes(data)
        paths.append(p)
    return paths


async def start(handler, ssl_context=None):
    app = web.Application()
    app.router.add_post("/api/offer", handler)
    server = TestServer(app)
    await server.start_server(ssl=ssl_context)
    return server


async def wait_for(predicate, seconds=10.0):
    for _ in range(int(seconds * 20)):
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


async def stop(conn, task):
    await conn.close()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_offer_sends_bearer_token_and_remembers_server_ice(caplog):
    caplog.set_level(logging.DEBUG)
    seen, pcs = {}, []

    async def offer(request):
        seen["auth"] = request.headers.get("Authorization")
        seen["query"] = request.query_string
        body = await request.json()
        pc = RTCPeerConnection()
        pcs.append(pc)
        await pc.setRemoteDescription(RTCSessionDescription(sdp=body["sdp"], type=body["type"]))
        await pc.setLocalDescription(await pc.createAnswer())
        return web.json_response({
            "sdp": pc.localDescription.sdp, "type": pc.localDescription.type,
            "ice_servers": [{"urls": ["turn:srv.example:3478"], "username": "u", "credential": "c"}],
        })

    server = await start(offer)
    state = ClientState()
    conn = Connection(ServerAccess(f"http://127.0.0.1:{server.port}", TOKEN), state, connect_timeout=20)
    task = asyncio.ensure_future(conn.run())
    try:
        ok = await wait_for(lambda: "auth" in seen and conn.ice_servers(), 20)
        assert ok  # data channel may never open here
        assert seen["auth"] == f"Bearer {TOKEN}"
        assert TOKEN not in seen["query"]
        assert [s.urls for s in conn.ice_servers()] == [["turn:srv.example:3478"]]
    finally:
        await stop(conn, task)
        for pc in pcs:
            await pc.close()
        await server.close()
    assert TOKEN not in caplog.text and TOKEN not in state["error"]


async def test_401_is_shown_and_does_not_retry_in_a_tight_loop(caplog):
    caplog.set_level(logging.DEBUG)
    calls = []

    async def deny(request):
        calls.append(1)
        return web.json_response({"error": "unauthorized"}, status=401)

    server = await start(deny)
    state = ClientState()
    conn = Connection(ServerAccess(f"http://127.0.0.1:{server.port}", TOKEN), state, auth_backoff=30)
    task = asyncio.ensure_future(conn.run())
    try:
        assert await wait_for(lambda: state["error"] == REJECTED_MESSAGE)
        await asyncio.sleep(1.5)  # the normal backoff would have retried by now
        assert len(calls) == 1
        assert state["connection"] == "reconnecting"
        assert "token" in state["error"] and TOKEN not in state["error"]
    finally:
        await stop(conn, task)
        await server.close()
    assert TOKEN not in caplog.text


async def test_tls_ca_is_used_and_verification_cannot_be_skipped(tmp_path):
    ca, cert, key = make_ca_and_server_cert(tmp_path)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert, key)
    seen = []

    async def deny(request):  # reaching the handler at all proves the TLS handshake worked
        seen.append(request.headers.get("Authorization"))
        return web.json_response({}, status=401)

    server = await start(deny, server_ctx)
    url = f"https://127.0.0.1:{server.port}"
    env = {"STANDIN_SERVER_URL": url, "STANDIN_API_TOKEN": TOKEN}
    try:
        # with the CA: handshake succeeds, and the 401 comes from the server
        state = ClientState()
        conn = Connection(ServerAccess.from_settings(settings_from_env({**env, "STANDIN_TLS_CA": str(ca)})), state)
        task = asyncio.ensure_future(conn.run())
        ok = await wait_for(lambda: state["error"] == REJECTED_MESSAGE)
        assert ok, state["error"]
        await stop(conn, task)
        assert seen == [f"Bearer {TOKEN}"]

        # without the CA: certificate verification fails, the server is never reached
        seen.clear()
        state = ClientState()
        conn = Connection(ServerAccess.from_settings(settings_from_env(env)), state)
        task = asyncio.ensure_future(conn.run())
        assert await wait_for(lambda: state["error"].startswith("connection:"))
        await stop(conn, task)
        assert seen == []
        assert TOKEN not in state["error"]
    finally:
        await server.close()


def test_access_kwargs_have_no_way_to_disable_verification(tmp_path):
    http = ServerAccess("http://127.0.0.1:1", "t")
    assert http.request_kwargs() == {"headers": {"Authorization": "Bearer t"}, "allow_redirects": False}
    ca, _, _ = make_ca_and_server_cert(tmp_path)
    s = settings_from_env({"STANDIN_SERVER_URL": "https://h.example", "STANDIN_API_TOKEN": "t", "STANDIN_TLS_CA": str(ca)})
    kwargs = ServerAccess.from_settings(s).request_kwargs()
    assert isinstance(kwargs["ssl"], ssl.SSLContext) and kwargs["ssl"].verify_mode == ssl.CERT_REQUIRED
    assert "Bearer" not in repr(ServerAccess.from_settings(s)) and "tok123" not in repr(ServerAccess("x", "tok123"))
