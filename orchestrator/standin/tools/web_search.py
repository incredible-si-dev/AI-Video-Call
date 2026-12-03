"""Web search through the self-hosted SearXNG instance. Nothing else leaves the server."""
from __future__ import annotations

from typing import Any

import httpx

from ..config import WebSearchConfig
from .base import UNAVAILABLE, ToolResult, nothing_found, query_schema


class WebSearchTool:
    name = "web_search"
    kind = "web"
    description = (
        "Search the web for current or uncertain facts. Use only when you are not sure; "
        "do not use it for questions about the owner's own work."
    )
    parameters = query_schema("What to search for, as a short search-engine query.")

    def __init__(self, cfg: WebSearchConfig, client: httpx.AsyncClient | None = None):
        self._cfg = cfg
        self._client = client or httpx.AsyncClient(timeout=cfg.timeout_s)

    async def run(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query", "")).strip()
        if not query:
            return nothing_found("web results (the query was empty)")
        try:
            resp = await self._client.get(
                self._cfg.searxng_url.rstrip("/") + "/search",
                params={"q": query, "format": "json"},
                timeout=self._cfg.timeout_s,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
        except (httpx.HTTPError, ValueError):
            return ToolResult(
                f"{UNAVAILABLE}: web search did not answer in time. Tell the caller you could not "
                "look it up right now.",
                found=False,
            )
        results = [r for r in results if r.get("title") or r.get("content")][:self._cfg.max_results]
        if not results:
            return nothing_found("web results")
        lines, sources = [], []
        for i, r in enumerate(results, 1):
            snippet = " ".join(str(r.get("content", "")).split())[:400]
            lines.append(f"[{i}] {r.get('title', '').strip()}: {snippet}")
            if r.get("url"):
                sources.append(str(r["url"]))
        return ToolResult("\n".join(lines), sources=sources)

    async def aclose(self) -> None:
        await self._client.aclose()
