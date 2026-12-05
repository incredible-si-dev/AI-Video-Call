"""Read-only file server. This is the security boundary of the owner's disk: every check is strict.

The same eligibility function is used to build the manifest and to serve a file.
"""
from __future__ import annotations

import asyncio
import hmac
import ipaddress
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from aiohttp import web

from ..config import FileAgentConfig
from .exclude import is_ignored_path

log = logging.getLogger(__name__)

TOKEN_ENV = "PC_AGENT_TOKEN"

KIND_EXTENSIONS: dict[str, frozenset[str]] = {
    "docs": frozenset({".pdf", ".docx", ".md", ".txt"}),
    "chat": frozenset({".json", ".txt"}),
    "code": frozenset({
        ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".java", ".kt", ".kts", ".scala",
        ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".m", ".lua",
        ".sh", ".bash", ".ps1", ".bat", ".sql", ".r", ".dart", ".vue", ".svelte",
        ".html", ".htm", ".css", ".scss", ".less", ".xml", ".json", ".yaml", ".yml", ".toml", ".ini",
        ".cfg", ".gradle", ".proto", ".md", ".rst", ".txt",
    }),
}


class FileAgentError(ValueError):
    """Invalid agent configuration (refuse to start)."""


class AccessDenied(Exception):
    """403."""


class NotFound(Exception):
    """404."""


class TooLarge(Exception):
    """413."""


@dataclass(frozen=True)
class Root:
    name: str
    kind: str
    path: Path  # resolved


# --- path checks ---------------------------------------------------------------------------------

def _check_relative(rel: Any) -> list[str]:
    """Lexical validation of the client-supplied relative path; returns its parts."""
    if not isinstance(rel, str) or not rel:
        raise AccessDenied("empty path")
    if "\x00" in rel or any(ord(c) < 32 for c in rel):
        raise AccessDenied("control character in path")
    if ":" in rel:  # drive letters, alternate data streams
        raise AccessDenied("':' not allowed in path")
    if "\\" in rel:
        raise AccessDenied("backslash not allowed in path")
    if rel.startswith("/"):  # absolute, UNC-like
        raise AccessDenied("absolute path")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise AccessDenied("invalid path segment")
    return parts


def locate(root: Root, rel: Any) -> Path:
    """Resolve ``rel`` below ``root`` or raise AccessDenied. Existence is not checked."""
    parts = _check_relative(rel)
    if is_ignored_path(rel):
        raise AccessDenied("ignored path")
    resolved = (root.path / Path(*parts)).resolve()
    if not resolved.is_relative_to(root.path):
        raise AccessDenied("outside the root")
    # symlinks inside the root may still point at an ignored/secret place
    if is_ignored_path(resolved.relative_to(root.path).as_posix()):
        raise AccessDenied("ignored path")
    return resolved


def check_file(root: Root, rel: Any, max_bytes: int) -> tuple[Path, os.stat_result]:
    """Everything that decides whether a file may be listed or served."""
    resolved = locate(root, rel)
    allowed = KIND_EXTENSIONS[root.kind]
    if Path(str(rel)).suffix.lower() not in allowed or resolved.suffix.lower() not in allowed:
        raise AccessDenied("extension not allowed")
    try:
        if not resolved.is_file():
            raise NotFound("not a regular file")
        st = resolved.stat()
    except OSError as exc:
        raise NotFound(str(exc)) from exc
    if st.st_size > max_bytes:
        raise TooLarge("file too large")
    return resolved, st


def build_manifest(roots: list[Root], max_bytes: int) -> dict:
    out = []
    for root in roots:
        files = []
        for dirpath, dirnames, filenames in os.walk(root.path, followlinks=False):
            here = Path(dirpath)
            rel_dir = here.relative_to(root.path).as_posix()
            prefix = "" if rel_dir == "." else rel_dir + "/"
            keep = []
            for d in dirnames:
                if is_ignored_path(prefix + d + "/x"):
                    continue
                try:
                    if not (here / d).resolve().is_relative_to(root.path):
                        continue  # symlink / junction leaving the root
                except OSError:
                    continue
                keep.append(d)
            dirnames[:] = keep
            for name in filenames:
                rel = prefix + name
                try:
                    _, st = check_file(root, rel, max_bytes)
                except (AccessDenied, NotFound, TooLarge, OSError):
                    continue
                files.append({"path": rel, "size": st.st_size, "mtime": st.st_mtime})
        files.sort(key=lambda f: f["path"])
        out.append({"name": root.name, "kind": root.kind, "files": files})
    return {"roots": out}


def read_limited(path: Path, max_bytes: int) -> bytes:
    with open(path, "rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise TooLarge("file too large")
    return data


# --- app -----------------------------------------------------------------------------------------

def resolve_token(cfg: FileAgentConfig) -> str:
    token = cfg.token or os.environ.get(TOKEN_ENV, "")
    if not token.strip():
        raise FileAgentError(
            f"file agent needs a token: set file_agent.token in the config or the {TOKEN_ENV} environment variable"
        )
    return token


def make_roots(cfg: FileAgentConfig) -> list[Root]:
    roots: list[Root] = []
    seen: set[str] = set()
    for r in cfg.roots:
        name = r.name.strip()
        if not name:
            raise FileAgentError("every file agent root needs a non-empty name")
        if name in seen:
            raise FileAgentError(f"duplicate file agent root name {name!r}")
        seen.add(name)
        if r.kind not in KIND_EXTENSIONS:
            raise FileAgentError(f"root {name!r}: kind must be one of code, docs, chat (got {r.kind!r})")
        path = Path(r.path)
        if not r.path or not path.is_dir():
            raise FileAgentError(f"root {name!r}: {r.path!r} is not a directory")
        roots.append(Root(name=name, kind=r.kind, path=path.resolve()))
    return roots


_CGNAT = ipaddress.ip_network("100.64.0.0/10")  # Tailscale addresses


def check_bind_host(host: str) -> None:
    """The agent is read-only but must never face the internet: loopback, or an explicitly configured
    private address (RFC 1918, link-local, ULA, or Tailscale's 100.64.0.0/10). Never a wildcard or a name."""
    try:
        addr = ipaddress.ip_address(host.strip().strip("[]"))
    except ValueError:
        raise FileAgentError(
            f"file_agent.host must be an IP address (loopback or a private address), got {host!r}"
        ) from None
    if addr.is_loopback:
        return
    private = addr.is_private or (addr.version == 4 and addr in _CGNAT)
    if addr.is_unspecified or addr.is_multicast or not private:
        raise FileAgentError(
            f"file_agent.host {host!r} would expose the file agent beyond a private network; "
            "use 127.0.0.1 or this PC's private address"
        )


def build_app(cfg: FileAgentConfig, token: Optional[str] = None) -> web.Application:
    secret = (token if token is not None else resolve_token(cfg)).encode("utf-8")
    if not secret.strip():
        raise FileAgentError("empty file agent token")
    roots = {r.name: r for r in make_roots(cfg)}
    max_bytes = int(cfg.max_file_mb * 1024 * 1024)

    def deny(status: int, message: str) -> web.Response:
        return web.json_response({"error": message}, status=status)

    @web.middleware
    async def auth(request: web.Request, handler: Any) -> web.StreamResponse:
        header = request.headers.get("Authorization", "")
        scheme, _, provided = header.partition(" ")
        ok = scheme.lower() == "bearer" and hmac.compare_digest(provided.strip().encode("utf-8"), secret)
        if not ok:
            return web.json_response(
                {"error": "unauthorized"}, status=401, headers={"WWW-Authenticate": "Bearer"}
            )
        return await handler(request)

    async def manifest(request: web.Request) -> web.Response:
        data = await asyncio.to_thread(build_manifest, list(roots.values()), max_bytes)
        return web.json_response(data)

    async def get_file(request: web.Request) -> web.Response:
        name, rel = request.query.get("root"), request.query.get("path")
        if name is None or rel is None:
            return deny(400, "root and path are required")
        root = roots.get(name)
        if root is None:
            return deny(404, "unknown root")
        try:
            resolved, _ = await asyncio.to_thread(check_file, root, rel, max_bytes)
            data = await asyncio.to_thread(read_limited, resolved, max_bytes)
        except AccessDenied as exc:
            return deny(403, str(exc))
        except TooLarge:
            return deny(413, "file too large")
        except (NotFound, OSError):
            return deny(404, "not found")
        return web.Response(body=data, content_type="application/octet-stream")

    app = web.Application(middlewares=[auth])
    app.router.add_get("/v1/manifest", manifest, allow_head=False)
    app.router.add_get("/v1/file", get_file, allow_head=False)
    return app


class FileAgent:
    """Owns the aiohttp runner so the client app (or ``__main__``) can start and stop it."""

    def __init__(self, cfg: FileAgentConfig, token: Optional[str] = None) -> None:
        check_bind_host(cfg.host)
        self.host = cfg.host
        self.port = cfg.port
        self.app = build_app(cfg, token)  # raises FileAgentError for a bad config / empty token
        self._runner: Optional[web.AppRunner] = None

    async def start(self) -> None:
        self._runner = web.AppRunner(self.app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.host, self.port).start()
        log.info("file agent on http://%s:%d", self.host, self.port)

    async def stop(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            await runner.cleanup()
