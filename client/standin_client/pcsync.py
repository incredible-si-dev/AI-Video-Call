"""PC folders push sync (docs/protocol.md section 3): manifest, upload what the server needs, commit.

The manifest and the eligibility checks reuse the file agent's code (``fileagent.server``), so the rules
(path safety, secret and ignored files, extensions, size limit) exist once. The client checks again before
every upload, so a server that asks for a secret file never gets it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import aiohttp

from .api import AuthRejected, ServerAccess
from .config import PcSyncConfig
from .fileagent.server import (
    AccessDenied, FileAgentError, NotFound, Root, TooLarge, build_manifest, check_file, make_roots, read_limited,
)
from .state import ClientState

log = logging.getLogger(__name__)

FIRST_SYNC_DELAY_S = 5.0  # let the call connection come up first


@dataclass
class SyncResult:
    finished_at: float = 0.0
    needed: int = 0
    sent: int = 0
    rejected: int = 0
    errors: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    ok: bool = True

    def summary(self) -> str:
        when = time.strftime("%H:%M:%S", time.localtime(self.finished_at)) if self.finished_at else "-"
        if not self.ok:
            return f"{when}: failed: {self.errors[0] if self.errors else 'unknown error'}"
        text = f"{when}: {self.sent} file(s) sent"
        if self.rejected:
            text += f", {self.rejected} rejected by the server"
        if self.errors:
            text += f", {len(self.errors)} error(s): {self.errors[0]}"
        else:
            text += ", no errors"
        return text


class PcSync:
    def __init__(self, access: ServerAccess, cfg: PcSyncConfig, state: ClientState, *, http_timeout: float = 60.0) -> None:
        self._access = access
        self._cfg = cfg
        self._state = state
        self._timeout = aiohttp.ClientTimeout(total=http_timeout)
        self._busy = asyncio.Lock()
        self._wake = asyncio.Event()
        self.last: Optional[SyncResult] = None

    def request_now(self) -> None:
        """Run a sync as soon as possible (event-loop thread only; ``App.sync_pc_now`` is the thread-safe entry)."""
        self._wake.set()

    async def run(self, first_delay: float = FIRST_SYNC_DELAY_S) -> None:
        """Sync at start-up, then every ``interval_minutes`` (0 = only on request)."""
        if not self._cfg.enabled:
            self._state.update(pc_sync="disabled (pc_sync.enabled is false)")
            return
        interval = max(0.0, float(self._cfg.interval_minutes)) * 60.0
        self._wake.clear()
        try:
            await asyncio.wait_for(self._wake.wait(), first_delay)
        except asyncio.TimeoutError:
            pass
        while True:
            self._wake.clear()
            await self.run_once()
            try:
                await asyncio.wait_for(self._wake.wait(), interval if interval > 0 else None)
            except asyncio.TimeoutError:
                pass

    async def run_once(self) -> SyncResult:
        """One sync; never raises (the outcome is in the result and in the UI state)."""
        if self._busy.locked():
            return self.last or SyncResult(ok=False, errors=["a sync is already running"])
        async with self._busy:
            self._state.update(pc_syncing=True)
            try:
                result = await self._sync()
            except AuthRejected as exc:
                result = SyncResult(ok=False, errors=[str(exc)])
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("PC sync failed: %s", exc)
                result = SyncResult(ok=False, errors=[f"{type(exc).__name__}: {exc}"])
            finally:
                self._state.update(pc_syncing=False)
            result.finished_at = time.time()
            self.last = result
            self._state.update(pc_sync=result.summary())
            log.info("PC sync: %s", result.summary())
            return result

    # --- the three steps ---------------------------------------------------------------------

    async def _sync(self) -> SyncResult:
        result = SyncResult()
        if not self._cfg.roots:
            result.ok = False
            result.errors.append("no folders configured (pc_sync.roots)")
            return result
        try:
            roots = {r.name: r for r in make_roots(self._cfg)}
        except FileAgentError as exc:
            result.ok = False
            result.errors.append(f"pc_sync config: {exc}")
            return result
        max_bytes = int(self._cfg.max_file_mb * 1024 * 1024)
        manifest = await asyncio.to_thread(build_manifest, list(roots.values()), max_bytes)
        listed = {(r["name"], f["path"]) for r in manifest["roots"] for f in r["files"]}

        async with aiohttp.ClientSession(timeout=self._timeout) as http:
            kwargs = self._access.request_kwargs()
            async with http.post(self._access.url("/api/pc/manifest"), json=manifest, **kwargs) as resp:
                self._access.raise_for_auth(resp.status)
                if resp.status != 200:
                    raise RuntimeError(f"/api/pc/manifest returned HTTP {resp.status}")
                reply = await resp.json()
            need = reply.get("need", []) if isinstance(reply, dict) else []
            result.rejected = int(reply.get("rejected", 0)) if isinstance(reply, dict) else 0
            result.needed = len(need)

            for item in need:  # sequential on purpose: polite to the uplink
                error = await self._upload(http, kwargs, roots, listed, max_bytes, item)
                if error is None:
                    result.sent += 1
                else:
                    result.errors.append(error)

            async with http.post(self._access.url("/api/pc/commit"), **kwargs) as resp:
                self._access.raise_for_auth(resp.status)
                if resp.status != 200:
                    raise RuntimeError(f"/api/pc/commit returned HTTP {resp.status}")
                result.report = await resp.json()
        return result

    async def _upload(
        self, http: aiohttp.ClientSession, kwargs: dict, roots: dict[str, Root],
        listed: set[tuple[str, str]], max_bytes: int, item: Any,
    ) -> Optional[str]:
        """Upload one requested file; returns an error text, or None on success."""
        name = item.get("root") if isinstance(item, dict) else None
        rel = item.get("path") if isinstance(item, dict) else None
        label = f"{name}/{rel}"
        root = roots.get(name) if isinstance(name, str) else None
        # Never trust the server's list: only files we ourselves put in the manifest, re-checked now.
        if root is None or (name, rel) not in listed:
            log.warning("server asked for a file that is not in the manifest: %s", label)
            return f"{label}: not in the manifest, not sent"
        try:
            resolved, st = await asyncio.to_thread(check_file, root, rel, max_bytes)
            data = await asyncio.to_thread(read_limited, resolved, max_bytes)
        except (AccessDenied, NotFound, TooLarge, OSError) as exc:
            log.warning("not sending %s: %s", label, exc)
            return f"{label}: not sent ({exc})"
        try:
            async with http.put(
                self._access.url("/api/pc/file"), params={"root": name, "path": rel}, data=data,
                **{**kwargs, "headers": {**kwargs["headers"], "X-Mtime": repr(st.st_mtime)}},
            ) as resp:
                self._access.raise_for_auth(resp.status)
                if resp.status != 200:
                    return f"{label}: server returned HTTP {resp.status}"
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            return f"{label}: upload failed ({type(exc).__name__})"
        return None
