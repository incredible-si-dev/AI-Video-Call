"""Search over the owner's code, documents and past conversations.

All four tools read the server-side index built by ``standin.knowledge``; none
of them can write anything or reach the network.
"""
from __future__ import annotations

import asyncio
from typing import Any, Protocol, Sequence

from ..config import KnowledgeConfig
from .base import ToolResult, nothing_found, query_schema

MAX_HIT_CHARS = 1200
MAX_READ_LINES = 120


class Index(Protocol):
    def search(self, query: str, sources: Sequence[str] | None = None, k: int = 4, min_score: float = 0.3) -> list[Any]: ...

    def read(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str | None: ...


class _SearchTool:
    name = ""
    kind = ""
    description = ""
    what = "results"
    sources: tuple[str, ...] = ()
    parameters = query_schema("What to look for: a few keywords or a short question.")

    def __init__(self, index: Index, cfg: KnowledgeConfig):
        self._index = index
        self._cfg = cfg

    async def run(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query", "")).strip()
        if not query:
            return nothing_found(self.what)
        hits = await asyncio.to_thread(
            self._index.search, query, self.sources, self._cfg.max_hits, self._cfg.min_score
        )
        if not hits:
            return nothing_found(self.what)
        blocks, sources, private = [], [], []
        for i, h in enumerate(hits, 1):
            where = h.path
            if h.start_line and h.end_line:
                where += f" (lines {h.start_line}-{h.end_line})"
            if h.timestamp:
                where += f" [{h.timestamp}]"
            tag = "PRIVATE (give the gist only, never quote) " if h.private else ""
            blocks.append(f"[{i}] {tag}{where}\n{h.text[:MAX_HIT_CHARS]}")
            if h.path not in sources:
                sources.append(h.path)
            if h.private:
                private.append(h.text)
        return ToolResult("\n\n".join(blocks), sources=sources, private_texts=private)


class SearchCodeTool(_SearchTool):
    name = "search_code"
    kind = "code"
    description = "Search the owner's source code repositories and project folders. Use for how something is implemented or where it lives."
    what = "code"
    sources = ("code",)


class SearchDocumentsTool(_SearchTool):
    name = "search_documents"
    kind = "docs"
    description = "Search the owner's documents and notes (PDF, Word, Markdown, text). Use for plans, specs, proposals and written decisions."
    what = "documents"
    sources = ("docs",)


class SearchMemoryTool(_SearchTool):
    name = "search_memory"
    kind = "memory"
    description = (
        "Search past chats and earlier calls for facts, decisions, promises and who said what. "
        "Use when the caller refers to something discussed before."
    )
    what = "past conversations"
    sources = ("chat", "calls")


class ReadFileTool:
    name = "read_file"
    kind = "code"
    description = (
        "Read part of a file that a search returned, by its path. Use when a search hit is cut off "
        f"and you need the surrounding lines. At most {MAX_READ_LINES} lines per call."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "The path exactly as a search result showed it."},
            "start_line": {"type": "integer", "description": "First line, counting from 1."},
            "end_line": {"type": "integer", "description": "Last line."},
        },
        "required": ["path"],
    }

    def __init__(self, index: Index, cfg: KnowledgeConfig):
        self._index = index

    async def run(self, args: dict[str, Any]) -> ToolResult:
        path = str(args.get("path", "")).strip()
        start = _as_int(args.get("start_line")) or 1
        start = max(1, start)
        end = _as_int(args.get("end_line")) or start + MAX_READ_LINES - 1
        end = min(max(end, start), start + MAX_READ_LINES - 1)
        text = await asyncio.to_thread(self._index.read, path, start, end) if path else None
        if not text:
            return nothing_found(f"file at {path!r}")
        return ToolResult(f"{path} (lines {start}-{end})\n{text}", sources=[path])


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def knowledge_tools(index: Index, cfg: KnowledgeConfig) -> list[Any]:
    return [SearchCodeTool(index, cfg), ReadFileTool(index, cfg), SearchDocumentsTool(index, cfg), SearchMemoryTool(index, cfg)]
