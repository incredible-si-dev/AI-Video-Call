from __future__ import annotations

import json
import os
import time

import httpx
import pytest

from standin.config import WebSearchConfig
from standin.engines.base import ToolCall
from standin.engines.fake import ScriptedLLM
from standin.knowledge import Chunk, Document, HashEmbedder, KnowledgeIndex, document_from_text
from standin.postcall import apply_retention, finish_call, send_telegram
from standin.tools.base import NOTHING_FOUND, TOOL_ERROR, UNAVAILABLE, ToolRegistry, ToolResult
from standin.tools.knowledge_tools import knowledge_tools
from standin.tools.web_search import WebSearchTool


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------- web search

async def test_web_search_formats_results_and_lists_sources():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"results": [
            {"title": "vLLM 1.2 released", "content": "Adds   faster\nstreaming.", "url": "https://example.org/a"},
            {"title": "Other", "content": "More", "url": "https://example.org/b"},
            {"title": "Third", "content": "x", "url": "https://example.org/c"},
        ]})

    tool = WebSearchTool(WebSearchConfig(searxng_url="http://searxng:8080/", max_results=2), _client(handler))
    result = await tool.run({"query": "vllm release"})
    assert seen["url"].startswith("http://searxng:8080/search?") and "format=json" in seen["url"]
    assert result.found and result.text.splitlines() == [
        "[1] vLLM 1.2 released: Adds faster streaming.", "[2] Other: More"]
    assert result.sources == ["https://example.org/a", "https://example.org/b"]


async def test_web_search_fails_soft():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    cfg = WebSearchConfig()
    timed_out = await WebSearchTool(cfg, _client(boom)).run({"query": "x"})
    assert not timed_out.found and timed_out.text.startswith(UNAVAILABLE)
    empty = await WebSearchTool(cfg, _client(lambda r: httpx.Response(200, json={"results": []}))).run({"query": "x"})
    assert not empty.found and empty.text.startswith(NOTHING_FOUND)
    broken = await WebSearchTool(cfg, _client(lambda r: httpx.Response(500))).run({"query": "x"})
    assert broken.text.startswith(UNAVAILABLE)
    assert (await WebSearchTool(cfg, _client(boom)).run({"query": "  "})).text.startswith(NOTHING_FOUND)


# ---------------------------------------------------------------- registry

class _Leaky:
    name, kind, description = "leaky", "web", "returns a secret"
    parameters = {"type": "object", "properties": {}}

    async def run(self, args):
        return ToolResult("The page said api_key = 'sk-abcdefghijklmnopqrstuvwxyz123456' somewhere.")


class _Broken(_Leaky):
    name = "broken"

    async def run(self, args):
        raise RuntimeError("database password is hunter2")


async def test_registry_redacts_isolates_failures_and_describes_tools():
    reg = ToolRegistry([_Leaky(), _Broken()])
    assert [s["function"]["name"] for s in reg.specs()] == ["leaky", "broken"]
    assert reg.specs()[0]["type"] == "function" and reg.kind_of("leaky") == "web"
    leaked = await reg.run(ToolCall("1", "leaky", {}))
    assert "sk-abc" not in leaked.text and "[REDACTED]" in leaked.text
    broken = await reg.run(ToolCall("2", "broken", {}))
    assert broken.text.startswith(TOOL_ERROR) and "hunter2" not in broken.text and not broken.found
    assert (await reg.run(ToolCall("3", "nope", {}))).text.startswith(TOOL_ERROR)
    assert not ToolRegistry() and reg


# ---------------------------------------------------------------- knowledge tools

@pytest.fixture
def index(tmp_path):
    idx = KnowledgeIndex(tmp_path / "index.sqlite", HashEmbedder())
    idx.upsert(document_from_text(
        "github:vlad/app/src/config.py", "code", "config.py",
        "def load_config(path):\n    \"\"\"Read bot.yaml and validate every key.\"\"\"\n    return parse_yaml(path)\n"))
    idx.upsert(document_from_text(
        "pc:notes/launch-plan.md", "docs", "launch-plan.md",
        "# Launch plan\n\nThe public launch is planned for the second week of March, after the security review.\n"))
    idx.upsert(Document(
        path="pc:chats/telegram.json#Alice", source="chat", title="Alice", fingerprint="f1",
        text="[2025-03-01 14:02] Alice: the vendor will miss the deadline again",
        chunks=(Chunk("[2025-03-01 14:02] Alice: the vendor will miss the deadline again",
                      authors=("Alice",), timestamp="2025-03-01T14:02:00", private=True),)))
    yield idx
    idx.close()


async def test_knowledge_tools_search_their_own_sources(index, cfg):
    tools = {t.name: t for t in knowledge_tools(index, cfg.knowledge)}
    assert set(tools) == {"search_code", "read_file", "search_documents", "search_memory"}

    docs = await tools["search_documents"].run({"query": "when is the public launch planned"})
    assert docs.found and "second week of March" in docs.text and docs.sources == ["pc:notes/launch-plan.md"]
    assert docs.private_texts == []

    code = await tools["search_code"].run({"query": "load config yaml"})
    assert code.sources == ["github:vlad/app/src/config.py"] and "(lines 1-" in code.text

    memory = await tools["search_memory"].run({"query": "vendor deadline"})
    assert "PRIVATE" in memory.text and memory.private_texts and memory.sources == ["pc:chats/telegram.json#Alice"]

    # Each tool sees only its own kind of source.
    assert not (await tools["search_code"].run({"query": "public launch March"})).found
    nothing = await tools["search_documents"].run({"query": "quarterly revenue forecast for Brazil"})
    assert not nothing.found and nothing.text.startswith(NOTHING_FOUND) and "Do not guess" in nothing.text
    assert not (await tools["search_documents"].run({"query": ""})).found


async def test_read_file_returns_a_bounded_line_range(index, cfg):
    read = {t.name: t for t in knowledge_tools(index, cfg.knowledge)}["read_file"]
    out = await read.run({"path": "github:vlad/app/src/config.py", "start_line": 2, "end_line": 2})
    assert out.text.splitlines() == ["github:vlad/app/src/config.py (lines 2-2)",
                                     '    """Read bot.yaml and validate every key."""']
    assert out.sources == ["github:vlad/app/src/config.py"]
    assert not (await read.run({"path": "C:/Windows/win.ini"})).found  # only indexed files exist to it
    assert not (await read.run({"path": ""})).found
    big = await read.run({"path": "github:vlad/app/src/config.py", "start_line": "1", "end_line": 99999})
    assert "(lines 1-120)" in big.text


# ---------------------------------------------------------------- after the call

async def _finished_call(harness, **kw):
    h = harness(**kw)
    await h.open()
    h.say()
    await h.idle()
    await h.session.stop()
    return h


async def test_finish_call_saves_summarises_delivers_and_remembers(harness, cfg, index):
    cfg.postcall.telegram.enabled = True
    cfg.postcall.telegram.chat_id = "42"
    cfg.secrets.telegram_bot_token = "1234567890:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw_"
    h = await _finished_call(harness, llm=ScriptedLLM(["It's going well."]))
    h.session.follow_ups.append("Asked for a commitment the stand-in did not give: \"Friday?\"")
    h.session.opened_sources.append("pc:notes/launch-plan.md")
    sent = []

    def telegram(request: httpx.Request) -> httpx.Response:
        sent.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"ok": True})

    result = await finish_call(h.session, cfg, ScriptedLLM(), index, _client(telegram))

    assert result.errors == [] and result.delivered == ["telegram"]
    assert sorted(p.name for p in result.folder.iterdir()) == [
        "metrics.json", "summary.md", "transcript.json", "transcript.md"]
    assert result.folder.parent.parent == cfg.path("data/calls")
    summary = (result.folder / "summary.md").read_text(encoding="utf-8")
    for section in ("## Topics discussed", "## Questions asked", "## Action items", "## Items to follow up",
                    "## Follow-ups noted by the stand-in", "## Files and pages the stand-in opened", "## Response time"):
        assert section in summary
    assert "- pc:notes/launch-plan.md" in summary and "did not give" in summary
    transcript = (result.folder / "transcript.md").read_text(encoding="utf-8")
    assert "Participant: How is the project going?" in transcript and "Vlad's assistant: It's going well." in transcript
    assert json.loads((result.folder / "metrics.json").read_text())["turns"][0]["eos_to_audio_ms"] is not None
    assert sent[0][0].endswith("/sendMessage") and sent[0][1]["chat_id"] == "42"
    assert sent[0][1]["text"].startswith("# Call summary")

    # The call is now searchable as memory.
    tools = {t.name: t for t in knowledge_tools(index, cfg.knowledge)}
    remembered = await tools["search_memory"].run({"query": "how is the project going"})
    assert remembered.found and remembered.sources[0].startswith("calls:")


async def test_test_call_is_saved_but_not_delivered_or_remembered(harness, cfg, index):
    cfg.postcall.telegram.enabled = True
    cfg.postcall.telegram.chat_id = "42"
    cfg.secrets.telegram_bot_token = "1234567890:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw_"
    cfg.postcall.email.enabled = True
    h = await _finished_call(harness)
    h.session.test = True
    sent = []
    result = await finish_call(h.session, cfg, ScriptedLLM(), index,
                               _client(lambda r: sent.append(r) or httpx.Response(200, json={"ok": True})))
    assert result.errors == [] and result.delivered == [] and sent == []
    assert (result.folder / "summary.md").is_file()
    assert index.paths("calls:") == []


async def test_transcript_storage_can_be_switched_off(harness, cfg, index):
    cfg.postcall.save_transcript = False
    h = await _finished_call(harness)
    result = await finish_call(h.session, cfg, ScriptedLLM(), index)
    assert sorted(p.name for p in result.folder.iterdir()) == ["metrics.json", "summary.md"]
    assert index.paths("calls:") == []


async def test_delivery_failure_is_reported_without_the_token(harness, cfg):
    token = "1234567890:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw_"
    cfg.postcall.telegram.enabled, cfg.postcall.telegram.chat_id = True, "42"
    cfg.secrets.telegram_bot_token = token
    h = await _finished_call(harness)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    result = await finish_call(h.session, cfg, ScriptedLLM(), None, _client(down))
    assert result.delivered == [] and result.folder is not None  # saving still happened
    assert len(result.errors) == 1 and token not in result.errors[0]
    refused = await finish_call(h.session, cfg, ScriptedLLM(), None, _client(lambda r: httpx.Response(403)))
    assert refused.errors == ["telegram: Telegram refused the message (HTTP 403)"]


async def test_long_telegram_messages_are_split(cfg):
    cfg.postcall.telegram.chat_id, cfg.secrets.telegram_bot_token = "42", "t"
    sizes = []

    def handler(request: httpx.Request) -> httpx.Response:
        sizes.append(len(json.loads(request.content)["text"]))
        return httpx.Response(200)

    await send_telegram(cfg, "x" * 9000, _client(handler))
    assert sizes == [4000, 4000, 1000]
    cfg.secrets.telegram_bot_token = ""
    with pytest.raises(RuntimeError, match="missing"):
        await send_telegram(cfg, "x", _client(handler))


def test_retention_removes_only_old_call_folders(cfg):
    root = cfg.path(cfg.postcall.calls_dir)
    old, new = root / "2026-01-01" / "100000_aaaa", root / "2026-12-01" / "100000_bbbb"
    for d in (old, new):
        d.mkdir(parents=True)
        (d / "summary.md").write_text("x")
    stale = time.time() - 40 * 86400
    os.utime(old, (stale, stale))
    assert apply_retention(cfg) == 0  # retention off by default
    cfg.postcall.retention_days = 30
    assert apply_retention(cfg) == 1
    assert not old.exists() and not old.parent.exists() and new.exists()
