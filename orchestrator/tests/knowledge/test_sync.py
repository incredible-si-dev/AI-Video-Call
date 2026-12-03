import json
import shutil
import subprocess

import httpx
import pytest

from standin.config import ServerFolder
from standin.knowledge import KnowledgeIndex, KnowledgeSync, HashEmbedder, open_index

SECRET = "ghp_" + "a1B2c3D4e5" * 4


@pytest.fixture
def idx(make_cfg):
    cfg = make_cfg()
    i = open_index(cfg)
    yield i
    i.close()


def test_open_index_location(make_cfg, tmp_path):
    cfg = make_cfg()
    i = open_index(cfg)
    i.close()
    assert (tmp_path / "data" / "index.sqlite").is_file()


# -- server folders ---------------------------------------------------------
def test_server_folder_sync(make_cfg, tmp_path):
    root = tmp_path / "docs_src"
    (root / "sub").mkdir(parents=True)
    (root / "a.md").write_text("The launch plan covers marketing budget.", encoding="utf-8")
    (root / "sub" / "code.py").write_text(f"API = '{SECRET}'\nprint('ok')\n", encoding="utf-8")
    (root / ".env").write_text("KEY=abc", encoding="utf-8")
    (root / "cert.pem").write_text("-----BEGIN PRIVATE KEY-----\nzzz\n-----END PRIVATE KEY-----", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "x.md").write_text("ignored dir", encoding="utf-8")
    (root / "pic.png").write_bytes(b"\x89PNG\x00\x00")
    cfg = make_cfg()
    cfg.knowledge.server_folders = [ServerFolder(path=str(root), kind="docs", name="work")]
    index = open_index(cfg)
    try:
        r = KnowledgeSync(cfg, index).run()
        assert r.errors == []
        assert index.paths() == ["server:work/a.md"]  # .py is not a docs extension
        assert r.added == 1 and r.skipped_secret == 2 and r.skipped_other >= 2
        assert index.search("launch plan marketing")[0].path == "server:work/a.md"

        r = KnowledgeSync(cfg, index).run()
        assert (r.added, r.updated, r.unchanged, r.removed) == (0, 0, 1, 0)

        (root / "a.md").write_text("Completely new content about gardening.", encoding="utf-8")
        r = KnowledgeSync(cfg, index).run()
        assert (r.added, r.updated) == (0, 1)
        assert index.search("launch plan marketing") == []

        (root / "a.md").unlink()
        r = KnowledgeSync(cfg, index).run()
        assert r.removed == 1 and index.paths() == []
    finally:
        index.close()


def test_server_folder_code_redaction_and_name_default(make_cfg, tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "cfg.py").write_text(f"TOKEN = '{SECRET}'\nvalue = 3\n", encoding="utf-8")
    cfg = make_cfg()
    cfg.knowledge.server_folders = [ServerFolder(path=str(root), kind="code")]
    index = open_index(cfg)
    try:
        r = KnowledgeSync(cfg, index).run()
        assert index.paths() == ["server:proj/cfg.py"]
        assert r.redactions >= 1
        text = index.read("server:proj/cfg.py")
        assert SECRET not in text and "value = 3" in text
        assert all(SECRET not in h.text for h in index.search("value cfg"))
    finally:
        index.close()


def test_size_limit_and_missing_folder(make_cfg, tmp_path):
    root = tmp_path / "big"
    root.mkdir()
    (root / "huge.txt").write_text("x" * 5000, encoding="utf-8")
    cfg = make_cfg()
    cfg.knowledge.max_file_mb = 0.001
    cfg.knowledge.server_folders = [
        ServerFolder(path=str(root), kind="docs", name="big"),
        ServerFolder(path=str(tmp_path / "nope"), kind="docs", name="gone"),
    ]
    index = open_index(cfg)
    try:
        r = KnowledgeSync(cfg, index).run()
        assert index.paths() == [] and r.skipped_other == 1
        assert len(r.errors) == 1 and "gone" in r.errors[0]
    finally:
        index.close()


def test_chat_folder_sync(make_cfg, tmp_path):
    root = tmp_path / "chats"
    root.mkdir()
    export = {"chats": {"list": [
        {"name": "Team", "messages": [{"type": "message", "date": "2025-01-01T10:00:00", "from": "Me", "text": "ship friday"}]},
        {"name": "Mom", "messages": [{"type": "message", "date": "2025-01-02T10:00:00", "from": "Mom", "text": f"wifi key {SECRET}"}]},
    ]}}
    (root / "result.json").write_text(json.dumps(export), encoding="utf-8")
    (root / "single.txt").write_text("Me: lunch ideas\nBob: pizza", encoding="utf-8")
    cfg = make_cfg()
    cfg.knowledge.owner_names = ["me"]
    cfg.knowledge.server_folders = [ServerFolder(path=str(root), kind="chat", name="tg")]
    index = open_index(cfg)
    try:
        r = KnowledgeSync(cfg, index).run()
        assert r.errors == []
        assert index.paths() == ["server:tg/result.json#Mom", "server:tg/result.json#Team", "server:tg/single.txt"]
        (team,) = index.search("ship friday", sources=["chat"])
        assert team.private is False and team.authors == ("Me",)
        (mom,) = index.search("wifi key", sources=["chat"])
        assert mom.private is True and SECRET not in mom.text
        r = KnowledgeSync(cfg, index).run()
        assert r.unchanged == 3 and r.added == 0
    finally:
        index.close()


# -- GitHub -----------------------------------------------------------------
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(cwd, *args):
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args],
        cwd=cwd, check=True, capture_output=True,
    )


@needs_git
def test_github_sync_clone_then_update(make_cfg, tmp_path):
    remote = tmp_path / "gh" / "acme" / "tool.git"
    remote.mkdir(parents=True)
    git(remote, "init", "-q")
    (remote / "src").mkdir()
    (remote / "src" / "app.py").write_text("def render_invoice(order):\n    return order.total\n", encoding="utf-8")
    (remote / ".env").write_text("SECRET=1", encoding="utf-8")
    git(remote, "add", "-A")
    git(remote, "commit", "-q", "-m", "one")

    fake_token = "ghp_FAKETOKEN" + "z9Y8x7W6v5" * 3
    cfg = make_cfg(github_token=fake_token)
    cfg.knowledge.github.repos = ["acme/tool"]
    index = open_index(cfg)
    base = (tmp_path / "gh").as_posix()
    try:
        r = KnowledgeSync(cfg, index, github_base=base).run()
        assert r.errors == [], r.errors
        assert index.paths() == ["github:acme/tool/src/app.py"]
        assert index.search("render invoice order")[0].source == "code"

        (remote / "src" / "app.py").write_text("def compute_refund(order):\n    return -order.total\n", encoding="utf-8")
        (remote / "src" / "new.py").write_text("VALUE = 1\n", encoding="utf-8")
        git(remote, "add", "-A")
        git(remote, "commit", "-q", "-m", "two")

        r = KnowledgeSync(cfg, index, github_base=base).run()
        assert r.errors == [], r.errors
        assert r.updated == 1 and r.added == 1
        assert index.search("compute refund")[0].path == "github:acme/tool/src/app.py"
        assert index.search("render invoice") == []

        mirror = tmp_path / "data" / "repos" / "acme__tool"
        assert fake_token not in (mirror / ".git" / "config").read_text(encoding="utf-8")

        # a failing clone must not leak the token either
        cfg.knowledge.github.repos = ["acme/missing"]
        r = KnowledgeSync(cfg, index, github_base=base).run()
        assert len(r.errors) == 1 and fake_token not in json.dumps(r.to_dict())
    finally:
        index.close()


def test_git_env_and_scrub(make_cfg):
    cfg = make_cfg(github_token="tok123")
    s = KnowledgeSync(cfg, KnowledgeIndex(":memory:", HashEmbedder()))
    env = s._git_env()
    assert env["GIT_CONFIG_COUNT"] == "1" and env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    assert env["GIT_CONFIG_VALUE_0"].startswith("AUTHORIZATION: basic ")
    assert "tok123" not in s._scrub("boom tok123 " + env["GIT_CONFIG_VALUE_0"].split()[-1])
    s.index.close()
    cfg2 = make_cfg()
    s2 = KnowledgeSync(cfg2, KnowledgeIndex(":memory:", HashEmbedder()))
    assert "GIT_CONFIG_VALUE_0" not in s2._git_env() or "GIT_CONFIG_VALUE_0" in __import__("os").environ
    s2.index.close()


def test_missing_git_is_recorded(make_cfg):
    cfg = make_cfg()
    cfg.knowledge.github.repos = ["a/b"]
    index = open_index(cfg)
    try:
        r = KnowledgeSync(cfg, index, git="definitely-not-git-xyz").run()
        assert len(r.errors) == 1 and "git" in r.errors[0]
    finally:
        index.close()


# -- PC agent -----------------------------------------------------------------
class Agent:
    def __init__(self, files, root="notes", kind="docs", token="pctok"):
        self.files = files  # rel -> (bytes, mtime)
        self.root, self.kind, self.token = root, kind, token
        self.manifest_extra = []
        self.down = False
        self.file_requests = []

    def manifest(self):
        entries = [{"path": p, "size": len(b), "mtime": m} for p, (b, m) in self.files.items()]
        entries += self.manifest_extra
        return {"roots": [{"name": self.root, "kind": self.kind, "files": entries}]}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("unreachable", request=request)
        if request.headers.get("authorization") != f"Bearer {self.token}":
            return httpx.Response(401)
        if request.url.path == "/v1/manifest":
            return httpx.Response(200, json=self.manifest())
        if request.url.path == "/v1/file":
            rel = request.url.params["path"]
            self.file_requests.append(rel)
            if rel in self.files:
                return httpx.Response(200, content=self.files[rel][0])
            return httpx.Response(404)
        return httpx.Response(404)


def pc_setup(make_cfg, agent):
    cfg = make_cfg(pc_agent_token=agent.token)
    cfg.knowledge.pc_agent.url = "http://agent.test:8765"
    client = httpx.Client(transport=httpx.MockTransport(agent))
    index = open_index(cfg)
    return cfg, index, client


def test_pc_agent_happy_path_and_unchanged(make_cfg, tmp_path):
    agent = Agent({"plan.md": (b"Hiring plan: two engineers in spring.", 100.0), "sub/x.md": (b"Other note text.", 5.0)})
    cfg, index, client = pc_setup(make_cfg, agent)
    try:
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert r.errors == [] and r.added == 2
        assert index.paths("pc:") == ["pc:notes/plan.md", "pc:notes/sub/x.md"]
        assert index.search("hiring plan engineers")[0].path == "pc:notes/plan.md"
        assert (tmp_path / "data" / "pc" / "notes" / "sub" / "x.md").read_bytes() == b"Other note text."
        assert sorted(agent.file_requests) == ["plan.md", "sub/x.md"]

        agent.file_requests.clear()
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert agent.file_requests == [] and r.unchanged == 2 and r.added == 0

        agent.files["plan.md"] = (b"Hiring plan: three engineers in summer.", 200.0)
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert agent.file_requests == ["plan.md"] and r.updated == 1

        del agent.files["sub/x.md"]
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert r.removed == 1 and index.paths("pc:") == ["pc:notes/plan.md"]
    finally:
        index.close()


def test_pc_agent_rejects_unsafe_manifest(make_cfg):
    agent = Agent({"ok.md": (b"fine text here", 1.0)})
    bad = ["../evil.md", "/abs.md", "C:/win.md", "a\\b.md", "a//b.md", "a/../b.md", ".env", "x/.ssh/id.md", ""]
    agent.manifest_extra = [{"path": p, "size": 3, "mtime": 1.0} for p in bad]
    cfg, index, client = pc_setup(make_cfg, agent)
    try:
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert index.paths("pc:") == ["pc:notes/ok.md"]
        assert agent.file_requests == ["ok.md"]
        assert r.skipped_secret >= 2
    finally:
        index.close()


def test_pc_agent_rejects_bad_root_name(make_cfg):
    agent = Agent({"ok.md": (b"fine text here", 1.0)}, root="../escape")
    cfg, index, client = pc_setup(make_cfg, agent)
    try:
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert index.paths("pc:") == [] and agent.file_requests == [] and r.errors
    finally:
        index.close()


def test_pc_agent_unreachable_keeps_documents(make_cfg):
    agent = Agent({"plan.md": (b"Hiring plan: two engineers.", 1.0)})
    cfg, index, client = pc_setup(make_cfg, agent)
    try:
        KnowledgeSync(cfg, index, http_client=client).run()
        assert index.paths("pc:") == ["pc:notes/plan.md"]
        agent.down = True
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert index.paths("pc:") == ["pc:notes/plan.md"]
        assert r.removed == 0 and len(r.errors) == 1 and "pc agent" in r.errors[0]
        agent.down = False
        agent.token = "other"
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert index.paths("pc:") == ["pc:notes/plan.md"] and len(r.errors) == 1
        assert "pctok" not in r.errors[0]
    finally:
        index.close()


def test_pc_download_failure_keeps_old_document(make_cfg):
    agent = Agent({"plan.md": (b"Hiring plan: two engineers.", 1.0)})
    cfg, index, client = pc_setup(make_cfg, agent)
    try:
        KnowledgeSync(cfg, index, http_client=client).run()
        agent.files["plan.md"] = (b"changed", 2.0)
        real = agent.files["plan.md"]
        del agent.files["plan.md"]
        agent.manifest_extra = [{"path": "plan.md", "size": real[0].__len__(), "mtime": 2.0}]
        r = KnowledgeSync(cfg, index, http_client=client).run()
        assert index.paths("pc:") == ["pc:notes/plan.md"] and r.removed == 0 and len(r.errors) == 1
    finally:
        index.close()
