"""PC folders push sync against a small fake server that implements the three endpoints."""
import logging

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from standin_client.api import REJECTED_MESSAGE, ServerAccess
from standin_client.config import PcSyncConfig, RootConfig
from standin_client.pcsync import PcSync
from standin_client.state import ClientState

TOKEN = "pc-sync-secret-token"


class FakeServer:
    def __init__(self, token=TOKEN):
        self.token = token
        self.manifest = None
        self.need_extra = []          # entries to request even though they are not eligible
        self.skip_need = set()        # (root, path) the server already has
        self.uploads = {}             # (root, path) -> (bytes, X-Mtime)
        self.commits = 0
        self.fail_paths = set()       # PUT answers 409 for these
        self.auth_seen = []
        self.order = []

    def app(self):
        @web.middleware
        async def auth(request, handler):
            self.auth_seen.append(request.headers.get("Authorization"))
            if request.headers.get("Authorization") != f"Bearer {self.token}":
                return web.json_response({"error": "unauthorized"}, status=401)
            return await handler(request)

        async def manifest(request):
            self.order.append("manifest")
            self.manifest = await request.json()
            need = [
                {"root": r["name"], "path": f["path"]}
                for r in self.manifest["roots"] for f in r["files"]
                if (r["name"], f["path"]) not in self.skip_need
            ]
            return web.json_response({"need": need + self.need_extra, "rejected": 2})

        async def put_file(request):
            self.order.append("file")
            key = (request.query["root"], request.query["path"])
            if key[1] in self.fail_paths:
                return web.json_response({"error": "size"}, status=409)
            self.uploads[key] = (await request.read(), request.headers.get("X-Mtime"))
            return web.json_response({"ok": True})

        async def commit(request):
            self.order.append("commit")
            self.commits += 1
            return web.json_response({"added": len(self.uploads), "updated": 0, "removed": 0,
                                      "unchanged": 0, "skipped": 0, "errors": []})

        app = web.Application(middlewares=[auth])
        app.router.add_post("/api/pc/manifest", manifest)
        app.router.add_put("/api/pc/file", put_file)
        app.router.add_post("/api/pc/commit", commit)
        return app


@pytest.fixture
def tree(tmp_path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "a.md").write_text("hello", encoding="utf-8")
    (docs / "sub" / "b.txt").write_text("bee", encoding="utf-8")
    (docs / "secrets.txt").write_text("pw")
    (docs / "run.exe").write_bytes(b"MZ")
    (docs / ".git").mkdir()
    (docs / ".git" / "x.txt").write_text("g")
    return docs


async def make(tree, fake=None, token=TOKEN, **cfg):
    fake = fake or FakeServer()
    server = TestServer(fake.app())
    await server.start_server()
    state = ClientState()
    access = ServerAccess(f"http://127.0.0.1:{server.port}", token)
    pcfg = PcSyncConfig(roots=[RootConfig(name="notes", path=str(tree), kind="docs")], **cfg)
    return fake, server, state, PcSync(access, pcfg, state)


async def test_push_flow_uploads_only_needed_files(tree, caplog):
    caplog.set_level(logging.DEBUG)
    fake = FakeServer()
    fake.skip_need = {("notes", "sub/b.txt")}
    fake, server, state, sync = await make(tree, fake)
    try:
        result = await sync.run_once()
    finally:
        await server.close()
    assert result.ok and result.sent == 1 and result.needed == 1 and result.rejected == 2 and not result.errors
    assert set(fake.uploads) == {("notes", "a.md")}
    data, mtime = fake.uploads[("notes", "a.md")]
    assert data == b"hello" and float(mtime) == pytest.approx((tree / "a.md").stat().st_mtime)
    assert fake.order == ["manifest", "file", "commit"] and fake.commits == 1
    assert result.report["added"] == 1
    # the manifest only lists eligible files
    assert {f["path"] for f in fake.manifest["roots"][0]["files"]} == {"a.md", "sub/b.txt"}
    assert set(fake.auth_seen) == {f"Bearer {TOKEN}"}
    assert "1 file(s) sent" in state["pc_sync"] and not state["pc_syncing"]
    assert TOKEN not in caplog.text and TOKEN not in state["pc_sync"]


async def test_secrets_never_uploaded_even_if_server_asks(tree):
    fake = FakeServer()
    fake.need_extra = [
        {"root": "notes", "path": "secrets.txt"},
        {"root": "notes", "path": ".git/x.txt"},
        {"root": "notes", "path": "run.exe"},
        {"root": "notes", "path": "../outside.txt"},
        {"root": "other", "path": "a.md"},
        "junk",
    ]
    fake, server, state, sync = await make(tree, fake)
    try:
        result = await sync.run_once()
    finally:
        await server.close()
    assert set(fake.uploads) == {("notes", "a.md"), ("notes", "sub/b.txt")}
    assert result.sent == 2 and len(result.errors) == 6
    assert fake.commits == 1
    assert "6 error(s)" in state["pc_sync"]


async def test_file_is_rechecked_at_upload_time(tree):
    """A listed file that grows past the size limit before its upload is not sent."""
    fake, server, state, sync = await make(tree, max_file_mb=1)
    big = tree / "sub" / "b.txt"
    original = sync._upload

    async def upload_after_growth(*args, **kwargs):
        big.write_bytes(b"x" * (1024 * 1024 + 10))
        return await original(*args, **kwargs)

    sync._upload = upload_after_growth
    try:
        result = await sync.run_once()
    finally:
        await server.close()
    assert ("notes", "sub/b.txt") not in fake.uploads
    assert any("sub/b.txt" in e for e in result.errors)


async def test_upload_errors_are_reported_and_commit_still_runs(tree):
    fake = FakeServer()
    fake.fail_paths = {"a.md"}
    fake, server, state, sync = await make(tree, fake)
    try:
        result = await sync.run_once()
    finally:
        await server.close()
    assert result.ok and result.sent == 1
    assert len(result.errors) == 1 and "a.md" in result.errors[0] and "409" in result.errors[0]
    assert fake.commits == 1
    assert "1 error(s)" in state["pc_sync"]


async def test_401_is_reported_and_nothing_is_sent(tree, caplog):
    caplog.set_level(logging.DEBUG)
    fake, server, state, sync = await make(tree, token="wrong-token-value")
    try:
        result = await sync.run_once()
    finally:
        await server.close()
    assert not result.ok and result.errors == [REJECTED_MESSAGE]
    assert REJECTED_MESSAGE in state["pc_sync"] and fake.uploads == {} and fake.commits == 0
    assert "wrong-token-value" not in caplog.text and "wrong-token-value" not in state["pc_sync"]


async def test_server_unreachable_is_reported(tree):
    state = ClientState()
    cfg = PcSyncConfig(roots=[RootConfig(name="notes", path=str(tree), kind="docs")])
    sync = PcSync(ServerAccess("http://127.0.0.1:1", TOKEN), cfg, state, http_timeout=2)
    result = await sync.run_once()
    assert not result.ok and state["pc_sync"].split(": ", 1)[1].startswith("failed")
    assert not state["pc_syncing"]


async def test_no_roots_and_disabled(tree):
    state = ClientState()
    sync = PcSync(ServerAccess("http://127.0.0.1:1", TOKEN), PcSyncConfig(), state)
    result = await sync.run_once()
    assert not result.ok and "no folders" in state["pc_sync"]
    state2 = ClientState()
    await PcSync(ServerAccess("http://127.0.0.1:1", TOKEN), PcSyncConfig(enabled=False), state2).run()
    assert "disabled" in state2["pc_sync"]


async def test_request_now_triggers_sync_and_interval_zero_waits(tree):
    import asyncio

    fake, server, state, sync = await make(tree, interval_minutes=0)
    task = asyncio.ensure_future(sync.run(first_delay=0))
    try:
        for _ in range(100):
            if fake.commits == 1:
                break
            await asyncio.sleep(0.05)
        assert fake.commits == 1
        await asyncio.sleep(0.3)
        assert fake.commits == 1  # interval 0: nothing until requested
        sync.request_now()
        for _ in range(100):
            if fake.commits == 2:
                break
            await asyncio.sleep(0.05)
        assert fake.commits == 2
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await server.close()
