"""Tools the LLM may call during a call. Every tool is read-only."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..engines.base import ToolCall
from ..knowledge.secrets import redact

log = logging.getLogger(__name__)

# Result prefixes the prompt rules and the fake LLM key on.
NOTHING_FOUND = "NOTHING_RELEVANT_FOUND"
UNAVAILABLE = "SEARCH_UNAVAILABLE"
TOOL_ERROR = "TOOL_ERROR"


@dataclass
class ToolResult:
    text: str  # what the LLM sees
    found: bool = True
    sources: list[str] = field(default_factory=list)  # files and pages opened; listed in the call summary
    private_texts: list[str] = field(default_factory=list)  # other people's messages; must not be quoted


class Tool(Protocol):
    name: str
    kind: str  # "web" | "docs" | "code" | "memory": picks the "one moment" line
    description: str
    parameters: dict[str, Any]  # JSON schema

    async def run(self, args: dict[str, Any]) -> ToolResult: ...


def nothing_found(what: str) -> ToolResult:
    return ToolResult(
        f"{NOTHING_FOUND}: no relevant {what}. Tell the caller you could not find it and that a "
        "follow-up will come. Do not guess.",
        found=False,
    )


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools = {t.name: t for t in tools or []}

    def __bool__(self) -> bool:
        return bool(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def kind_of(self, name: str) -> str:
        tool = self._tools.get(name)
        return tool.kind if tool else "web"

    def specs(self) -> list[dict[str, Any]]:
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in self._tools.values()
        ]

    async def run(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(f"{TOOL_ERROR}: there is no tool named {call.name!r}.", found=False)
        try:
            result = await tool.run(call.arguments)
        except Exception:
            log.exception("tool %s failed", call.name)
            return ToolResult(
                f"{TOOL_ERROR}: the lookup failed. Tell the caller you could not check right now.", found=False
            )
        # Tools already redact what they index; this catches anything that slipped through (web pages, say).
        result.text, _ = redact(result.text)
        return result


def query_schema(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"query": {"type": "string", "description": description}},
        "required": ["query"],
    }
