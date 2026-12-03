"""LLM engine: streaming client for vLLM's OpenAI-compatible chat endpoint."""
from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from ..config import Config
from .base import LLMEvent, TextDelta, ToolCall

_OPEN, _CLOSE = "<think>", "</think>"


class ThinkFilter:
    """Drops ``<think>...</think>`` blocks from a stream of text deltas, even when
    a tag is split across deltas. Thinking is switched off in the request, so
    this only guards against a template or model that leaks it anyway."""

    def __init__(self) -> None:
        self._held = ""
        self._thinking = False
        self._strip_ws = False  # whitespace right after a closed block is dropped

    def feed(self, text: str) -> str:
        buf = self._held + text
        self._held = ""
        out: list[str] = []
        while buf:
            tag = _CLOSE if self._thinking else _OPEN
            i = buf.find(tag)
            if i >= 0:
                if not self._thinking:
                    out.append(buf[:i])
                buf = buf[i + len(tag):]
                self._thinking = not self._thinking
                self._strip_ws = not self._thinking
                continue
            keep = _partial_suffix(buf, tag)  # tail that may be the start of the tag
            visible, self._held = buf[: len(buf) - keep], buf[len(buf) - keep:]
            if not self._thinking:
                out.append(visible)
            break
        result = "".join(out)
        if self._strip_ws and result:
            result = result.lstrip()
            if result:
                self._strip_ws = False
        return result

    def flush(self) -> str:
        held, self._held = self._held, ""
        return "" if self._thinking else held


def _partial_suffix(s: str, tag: str) -> int:
    for n in range(min(len(tag) - 1, len(s)), 0, -1):
        if s.endswith(tag[:n]):
            return n
    return 0


class VLLMEngine:
    def __init__(self, base_url: str, model: str, temperature: float = 0.6, max_tokens: int = 220,
                 connect_timeout_s: float = 5.0, read_timeout_s: float = 60.0):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._timeout = httpx.Timeout(read_timeout_s, connect=connect_timeout_s)
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_config(cls, cfg: Config, base_url: str) -> "VLLMEngine":
        return cls(base_url, cfg.llm.model, cfg.llm.temperature, cfg.llm.max_tokens)

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _body(self, messages, tools, max_tokens) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[LLMEvent]:
        calls: dict[int, dict[str, str]] = {}
        think = ThinkFilter()
        # Leaving this block (stream end, aclose() or task cancellation) closes the
        # connection, which is what makes vLLM abort the request.
        async with self._http().stream("POST", self.url, json=self._body(messages, tools, max_tokens)) as resp:
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode("utf-8", "replace")[:300]
                raise RuntimeError(f"vLLM returned HTTP {resp.status_code}: {detail}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        text = think.feed(content)
                        if text:
                            yield TextDelta(text)
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(int(tc.get("index", 0)), {"id": "", "name": "", "args": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
        tail = think.flush()
        if tail:
            yield TextDelta(tail)
        for index in sorted(calls):
            c = calls[index]
            if c["name"]:
                yield ToolCall(id=c["id"] or f"call_{index}", name=c["name"], arguments=_parse_args(c["args"]))


def _parse_args(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return {"_raw": raw}
    return value if isinstance(value, dict) else {"_raw": raw}
