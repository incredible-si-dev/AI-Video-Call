"""A CallSession running on the real HTTP clients against fake servers."""
import asyncio

import numpy as np

from standin.engines.remote import RemoteTTS
from standin.engines.vllm import VLLMEngine
from standin.tools.base import ToolResult

from fakeservers import content_chunk, sse, tool_chunk

DONE = b"data: [DONE]\n\n"


class DocsTool:
    name = "search_documents"
    kind = "docs"
    description = "test"
    parameters = {"type": "object", "properties": {"query": {"type": "string"}}}

    def __init__(self):
        self.calls = []

    async def run(self, args):
        self.calls.append(args)
        return ToolResult("[1] docs:plan.md\nThe launch is planned for March.", sources=["docs:plan.md"])


def tone_bytes(ms: int = 100, rate: int = 22050) -> bytes:
    t = np.arange(int(rate * ms / 1000)) / rate
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


async def test_full_reply_through_real_clients(harness, vllm_server, audio_server):
    audio_server.tts_rate = "22050"
    pcm = tone_bytes()
    audio_server.tts_chunks = [pcm[:-1], pcm[-1:]]  # odd split inside a sample
    vllm_server.scripts.append([sse(content_chunk("It is going ")), sse(content_chunk("well. We shipped it.")), DONE])
    llm = VLLMEngine(vllm_server.url, "qwen3-32b-awq")
    tts = RemoteTTS(audio_server.url)
    h = harness(llm=llm, tts=tts)
    await h.open()
    audio_server.tts_requests.clear()
    h.say()
    await h.idle()
    assert h.bot_lines()[-1] == "It is going well. We shipped it."
    assert any("going well" in r["text"] for r in audio_server.tts_requests)
    assert vllm_server.requests[0]["stream"] is True
    assert tts.sample_rate == 22050
    await llm.aclose()
    await tts.aclose()


async def test_tool_call_round_trip_through_real_clients(harness, vllm_server, audio_server):
    tool = DocsTool()
    pcm = tone_bytes()
    audio_server.tts_chunks = [pcm]
    vllm_server.scripts.append([
        sse(tool_chunk(0, id="call_1", name="search_documents")),
        sse(tool_chunk(0, args='{"query": "lau')),
        sse(tool_chunk(0, args='nch"}')),
        sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        DONE,
    ])
    vllm_server.scripts.append([sse(content_chunk("The launch is planned for March.")), DONE])
    llm = VLLMEngine(vllm_server.url, "qwen3-32b-awq")
    tts = RemoteTTS(audio_server.url)
    h = harness(llm=llm, tts=tts, tools=[tool])
    await h.open()
    h.say()
    await h.idle()
    assert tool.calls == [{"query": "launch"}]
    assert h.bot_lines()[-1] == "The launch is planned for March."
    first, second = vllm_server.requests[:2]
    assert first["tools"][0]["function"]["name"] == "search_documents" and first["tool_choice"] == "auto"
    roles = [m["role"] for m in second["messages"]]
    assert roles[-2:] == ["assistant", "tool"]
    assert second["messages"][-2]["tool_calls"][0]["id"] == "call_1"
    assert "March" in second["messages"][-1]["content"]
    assert h.session.opened_sources == ["docs:plan.md"]
    out = await h.play(200)
    assert out.dtype == np.int16
    await llm.aclose()
    await tts.aclose()
