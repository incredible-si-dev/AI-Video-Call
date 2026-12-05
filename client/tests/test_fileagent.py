import os

import pytest
from aiohttp.test_utils import TestClient, TestServer

from standin_client.config import FileAgentConfig, RootConfig
from standin_client.fileagent import FileAgent, FileAgentError, build_app

TOKEN = "s3cret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def make_tree(tmp_path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "a.md").write_text("hello", encoding="utf-8")
    (docs / "sub" / "b.txt").write_text("bee", encoding="utf-8")
    (docs / "run.exe").write_bytes(b"MZ")                     # wrong extension
    (docs / "credentials.json").write_text("{}")              # secret by name (json not even docs)
    (docs / "secrets.txt").write_text("pw")                   # secret by name, allowed extension
    (docs / ".ssh").mkdir()
    (docs / ".ssh" / "notes.md").write_text("k")              # secret dir
    (docs / ".git").mkdir()
    (docs / ".git" / "config.txt").write_text("g")            # ignored dir
    (docs / "dir.md").mkdir()
    (docs / "big.txt").write_bytes(b"x" * (1024 * 1024 + 10))  # over 1 MB limit used below
    (tmp_path / "outside.txt").write_text("OUT")
    return docs


def cfg_for(docs, **kw):
    return FileAgentConfig(
        enabled=True, token=TOKEN, max_file_mb=1,
        roots=[RootConfig(name="notes", path=str(docs), kind="docs")], **kw,
    )


@pytest.fixture
async def client(tmp_path):
    docs = make_tree(tmp_path)
    c = TestClient(TestServer(build_app(cfg_for(docs))))
    await c.start_server()
    yield c
    await c.close()


async def get(client, root="notes", path="a.md", headers=AUTH):
    return await client.get("/v1/file", params={"root": root, "path": path}, headers=headers)


async def test_requires_token(client):
    assert (await client.get("/v1/manifest")).status == 401
    assert (await client.get("/v1/manifest", headers={"Authorization": "Bearer wrong"})).status == 401
    assert (await client.get("/v1/manifest", headers={"Authorization": TOKEN})).status == 401
    assert (await get(client, headers={})).status == 401
    assert (await client.get("/v1/manifest", headers=AUTH)).status == 200


async def test_manifest_lists_only_eligible_files(client):
    data = await (await client.get("/v1/manifest", headers=AUTH)).json()
    assert [r["name"] for r in data["roots"]] == ["notes"] and data["roots"][0]["kind"] == "docs"
    files = {f["path"]: f for f in data["roots"][0]["files"]}
    assert set(files) == {"a.md", "sub/b.txt"}
    assert files["a.md"]["size"] == 5 and isinstance(files["a.md"]["mtime"], float)


async def test_serves_file(client):
    r = await get(client)
    assert r.status == 200 and await r.read() == b"hello"
    assert r.content_type == "application/octet-stream"
    assert (await get(client, path="sub/b.txt")).status == 200


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt", "sub/../../outside.txt", "..", "/etc/passwd", "/a.md", "C:/Windows/win.ini",
        "C:\\Windows\\win.ini", "..\\outside.txt", "sub\\b.txt", "\\\\server\\share\\x.txt", "//server/share/x.txt",
        "a.md\x00.exe", "a.md:stream", "a.md::$DATA", "sub//b.txt", "./a.md", "sub/",
    ],
)
async def test_traversal_variants_refused(client, path):
    assert (await get(client, path=path)).status == 403


async def test_absolute_path_of_real_file_refused(client, tmp_path):
    assert (await get(client, path=str(tmp_path / "outside.txt"))).status == 403
    assert (await get(client, path=str(tmp_path / "docs" / "a.md"))).status == 403


@pytest.mark.parametrize("path", ["credentials.json", "secrets.txt", ".ssh/notes.md", ".git/config.txt"])
async def test_secret_and_ignored_refused_even_if_requested(client, path):
    assert (await get(client, path=path)).status == 403


async def test_wrong_extension_refused(client):
    assert (await get(client, path="run.exe")).status == 403


async def test_oversized_refused(client):
    assert (await get(client, path="big.txt")).status == 413


async def test_missing_and_directory_404(client):
    assert (await get(client, path="nope.md")).status == 404
    assert (await get(client, path="dir.md")).status == 404  # directory, not a regular file
    assert (await get(client, root="other")).status == 404


async def test_missing_params_400(client):
    assert (await client.get("/v1/file", headers=AUTH)).status == 400


@pytest.mark.parametrize("method", ["post", "put", "delete", "patch"])
async def test_write_methods_not_allowed(client, method):
    r = await getattr(client, method)("/v1/file?root=notes&path=a.md", headers=AUTH)
    assert r.status == 405
    r = await getattr(client, method)("/v1/manifest", headers=AUTH)
    assert r.status == 405


async def test_symlink_escaping_root_refused(tmp_path):
    docs = make_tree(tmp_path)
    link = docs / "escape.txt"
    try:
        os.symlink(tmp_path / "outside.txt", link)
    except (OSError, NotImplementedError):
        pytest.skip("OS will not create symlinks (needs privilege / developer mode)")
    c = TestClient(TestServer(build_app(cfg_for(docs))))
    await c.start_server()
    try:
        assert (await get(c, path="escape.txt")).status == 403
        data = await (await c.get("/v1/manifest", headers=AUTH)).json()
        assert "escape.txt" not in {f["path"] for f in data["roots"][0]["files"]}
    finally:
        await c.close()


async def test_symlink_to_secret_inside_root_refused(tmp_path):
    docs = make_tree(tmp_path)
    try:
        os.symlink(docs / "secrets.txt", docs / "innocent.txt")
    except (OSError, NotImplementedError):
        pytest.skip("OS will not create symlinks (needs privilege / developer mode)")
    c = TestClient(TestServer(build_app(cfg_for(docs))))
    await c.start_server()
    try:
        assert (await get(c, path="innocent.txt")).status == 403
    finally:
        await c.close()


def test_refuses_empty_token(tmp_path, monkeypatch):
    docs = make_tree(tmp_path)
    monkeypatch.delenv("PC_AGENT_TOKEN", raising=False)
    cfg = cfg_for(docs)
    cfg.token = ""
    with pytest.raises(FileAgentError):
        build_app(cfg)
    monkeypatch.setenv("PC_AGENT_TOKEN", "from-env")
    build_app(cfg)  # env token is accepted


def test_root_validation(tmp_path):
    docs = make_tree(tmp_path)
    good = RootConfig(name="a", path=str(docs), kind="docs")
    for roots in (
        [RootConfig(name="", path=str(docs), kind="docs")],
        [good, RootConfig(name="a", path=str(docs), kind="code")],
        [RootConfig(name="b", path=str(docs), kind="video")],
        [RootConfig(name="c", path=str(tmp_path / "missing"), kind="docs")],
    ):
        with pytest.raises(FileAgentError):
            build_app(FileAgentConfig(token=TOKEN, roots=roots))


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "93.184.216.34", "8.8.8.8", "standin.example.com", "", "224.0.0.1"])
def test_agent_refuses_public_or_wildcard_bind(tmp_path, host):
    docs = make_tree(tmp_path)
    cfg = cfg_for(docs)
    cfg.host = host
    with pytest.raises(FileAgentError):
        FileAgent(cfg)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "192.168.1.20", "10.0.0.5", "172.16.3.4", "100.64.0.10"])
def test_agent_accepts_loopback_and_private_bind(tmp_path, host):
    docs = make_tree(tmp_path)
    cfg = cfg_for(docs)
    cfg.host = host
    assert FileAgent(cfg).host == host
