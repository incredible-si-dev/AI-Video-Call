import asyncio
import contextlib

import pytest

from standin.engines.base import TextDelta, ToolCall, complete
from standin.engines.vllm import ThinkFilter, VLLMEngine

from fakeservers import content_chunk, sse, tool_chunk

DONE = b"data: [DONE]\n\n"
TOOLS = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]


async def collect(engine, *a, **kw):
    return [ev async for ev in engine.stream_chat(*a, **kw)]


async def test_text_deltas_and_request_body(vllm_server):
    vllm_server.scripts.append([sse(content_chunk("Hello")), sse(content_chunk(" world")),
                                sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}), DONE])
    eng = VLLMEngine(vllm_server.url, "qwen3-32b-awq", temperature=0.3, max_tokens=99)
    events = await collect(eng, [{"role": "user", "content": "hi"}])
    await eng.aclose()
    assert events == [TextDelta("Hello"), TextDelta(" world")]
    body = vllm_server.requests[0]
    assert body["model"] == "qwen3-32b-awq" and body["stream"] is True
    assert body["max_tokens"] == 99 and body["temperature"] == 0.3
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tools" not in body and "tool_choice" not in body


async def test_explicit_max_tokens_and_tools_sent(vllm_server):
    vllm_server.scripts.append([DONE])
    eng = VLLMEngine(vllm_server.url, "m")
    await collect(eng, [], TOOLS, 7)
    await eng.aclose()
    body = vllm_server.requests[0]
    assert body["max_tokens"] == 7 and body["tools"] == TOOLS and body["tool_choice"] == "auto"


async def test_split_think_block_is_dropped(vllm_server):
    pieces = ["<th", "ink>plan the ", "answer</thi", "nk>\n\nSure", ", ok <", "b> done"]
    vllm_server.scripts.append([sse(content_chunk(p)) for p in pieces] + [DONE])
    eng = VLLMEngine(vllm_server.url, "m")
    text = "".join(e.text for e in await collect(eng, []))
    await eng.aclose()
    assert text == "Sure, ok <b> done"


async def test_two_tool_calls_in_fragments(vllm_server):
    chunks = [
        sse(content_chunk("One moment. ")),
        sse(tool_chunk(0, id="call_a", name="web_")),
        sse(tool_chunk(0, name="search")),
        sse(tool_chunk(1, id="call_b", name="search_docs", args="")),
        sse(tool_chunk(0, args='{"que')),
        sse(tool_chunk(1, args='{"query": "sp')),
        sse(tool_chunk(0, args='ry": "ne')),
        sse(tool_chunk(1, args='ec", "n": ')),
        sse(tool_chunk(0, args='ws"}')),
        sse(tool_chunk(1, args="3}")),
        sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        DONE,
    ]
    vllm_server.scripts.append(chunks)
    eng = VLLMEngine(vllm_server.url, "m")
    events = await collect(eng, [], TOOLS)
    await eng.aclose()
    assert events == [
        TextDelta("One moment. "),
        ToolCall("call_a", "web_search", {"query": "news"}),
        ToolCall("call_b", "search_docs", {"query": "spec", "n": 3}),
    ]


async def test_invalid_tool_json_passes_raw(vllm_server):
    vllm_server.scripts.append([sse(tool_chunk(0, id="c1", name="web_search", args='{"query": "oops')), DONE])
    eng = VLLMEngine(vllm_server.url, "m")
    events = await collect(eng, [], TOOLS)
    await eng.aclose()
    assert events == [ToolCall("c1", "web_search", {"_raw": '{"query": "oops'})]


async def test_tool_call_without_arguments_or_id(vllm_server):
    vllm_server.scripts.append([sse(tool_chunk(0, name="ping")), DONE])
    eng = VLLMEngine(vllm_server.url, "m")
    events = await collect(eng, [], TOOLS)
    await eng.aclose()
    assert events == [ToolCall("call_0", "ping", {})]


async def test_stream_without_done_still_ends(vllm_server):
    vllm_server.scripts.append([sse(content_chunk("hi"))])
    eng = VLLMEngine(vllm_server.url, "m")
    assert await complete(eng, [{"role": "user", "content": "x"}]) == "hi"
    await eng.aclose()


async def test_http_error_raises(vllm_server):
    vllm_server.status = 500
    eng = VLLMEngine(vllm_server.url, "m")
    with pytest.raises(RuntimeError, match="HTTP 500"):
        await collect(eng, [])
    await eng.aclose()


async def test_connection_error_raises():
    eng = VLLMEngine("http://127.0.0.1:1", "m")
    with pytest.raises(Exception):
        await collect(eng, [])
    await eng.aclose()


async def test_cancel_mid_stream_closes_connection(vllm_server):
    vllm_server.endless = True
    eng = VLLMEngine(vllm_server.url, "m")
    got = asyncio.Event()

    async def consume():
        async for _ in eng.stream_chat([]):
            got.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(got.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(vllm_server.disconnected.wait(), 2)
    await eng.aclose()


async def test_aclose_of_stream_closes_connection(vllm_server):
    vllm_server.endless = True
    eng = VLLMEngine(vllm_server.url, "m")
    stream = eng.stream_chat([])
    async with contextlib.aclosing(stream):
        async for _ in stream:
            break
    await asyncio.wait_for(vllm_server.disconnected.wait(), 2)
    await eng.aclose()


def test_think_filter_unit():
    f = ThinkFilter()
    out = "".join(f.feed(p) for p in ["a<", "think>x</think>b", "<think>unterminated"]) + f.flush()
    assert out == "ab"
    g = ThinkFilter()
    assert g.feed("5 < 6 and <thi") + g.flush() == "5 < 6 and <thi"
