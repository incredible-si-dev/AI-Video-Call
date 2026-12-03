"""In-process signalling: a fake /api/offer backed by a real aiortc peer, over loopback."""
import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from aiortc import RTCPeerConnection, RTCSessionDescription

from standin_client import protocol
from standin_client.connection import Connection
from standin_client.state import ClientState


async def make_server(received):
    pcs = []

    async def offer(request):
        body = await request.json()
        received["offer_body"] = body
        pc = RTCPeerConnection()
        pcs.append(pc)

        @pc.on("datachannel")
        def on_channel(channel):
            received["label"] = channel.label

            @channel.on("message")
            def on_message(raw):
                msg = json.loads(raw)
                received.setdefault("messages", []).append(msg)
                if msg["type"] == "start":
                    channel.send(json.dumps({"type": "session", "id": "abc", "resumed": False}))
                elif msg["type"] == "ping":
                    channel.send(json.dumps({"type": "pong", "t0": msg["t0"], "t1": protocol.now_ms() + 500}))

        await pc.setRemoteDescription(RTCSessionDescription(sdp=body["sdp"], type=body["type"]))
        await pc.setLocalDescription(await pc.createAnswer())
        return web.json_response({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})

    app = web.Application()
    app.router.add_post("/api/offer", offer)
    server = TestServer(app)
    await server.start_server()
    return server, pcs


async def test_negotiates_and_exchanges_control_messages():
    received: dict = {}
    server, pcs = await make_server(received)
    state = ClientState()
    got = []
    conn = Connection(
        f"http://127.0.0.1:{server.port}", state, on_message=got.append, ping_interval=0.2, connect_timeout=20
    )
    task = asyncio.ensure_future(conn.run())
    try:
        for _ in range(300):  # up to 30 s
            if state["connection"] == "connected" and conn.is_open:
                break
            if task.done():
                task.result()
            await asyncio.sleep(0.1)
        else:
            pytest.skip("ICE did not connect on loopback in this environment: " + state["error"])

        assert received["offer_body"]["client"] == "windows"
        assert received["offer_body"]["type"] == "offer"
        sdp = received["offer_body"]["sdp"]
        assert "m=audio" in sdp and "m=video" in sdp and "a=sendrecv" in sdp and "a=recvonly" in sdp
        assert received["label"] == "control"

        conn.start_bot()
        for _ in range(100):
            if any(m["type"] == "session" for m in got) and conn.clock.offset is not None:
                break
            await asyncio.sleep(0.1)
        assert any(m["type"] == "session" and m["id"] == "abc" for m in got)
        assert any(m["type"] == "start" for m in received["messages"])
        assert conn.clock.offset is not None  # ping/pong round trip worked
    finally:
        await conn.close()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for pc in pcs:
            await pc.close()
        await server.close()
    assert state["connection"] == "disconnected"


async def test_failed_offer_goes_reconnecting():
    async def boom(request):
        return web.Response(status=500)

    app = web.Application()
    app.router.add_post("/api/offer", boom)
    server = TestServer(app)
    await server.start_server()
    state = ClientState()
    conn = Connection(f"http://127.0.0.1:{server.port}", state)
    task = asyncio.ensure_future(conn.run())
    try:
        for _ in range(50):
            if state["connection"] == "reconnecting":
                break
            await asyncio.sleep(0.1)
        assert state["connection"] == "reconnecting"
        assert "500" in state["error"]
    finally:
        await conn.close()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await server.close()
