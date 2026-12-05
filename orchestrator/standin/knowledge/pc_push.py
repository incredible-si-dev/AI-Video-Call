"""PC folders pushed by the Windows client (docs/protocol.md section 3).

The server cannot reach the PC (NAT, VPN), so the client sends a manifest of its
allowed folders, uploads the files the server asks for, then commits. The server
keeps a mirror under ``<knowledge data dir>/pc/<root>/<path>`` and indexes it as
``pc:<root>/<path>``. Every rule the client applies (path safety, secret and
ignored files, extensions, size) is applied here again.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from .sync import KnowledgeSync, SyncReport, _safe_rel
from .secrets import is_ignored_path
from .loaders import allowed_ext

_ROOT_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_KINDS = ("code", "docs", "chat")
MAX_FILES = 50_000


class PushError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class _Entry:
    size: int
    mtime: float


class PcMirror:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = cfg.path(cfg.knowledge.data_dir) / "pc"
        self._state_file = cfg.path(cfg.knowledge.data_dir) / "pc_push.json"
        self.max_bytes = int(cfg.knowledge.max_file_mb * 1024 * 1024)
        # The manifest last received: {root: {"kind": k, "files": {path: _Entry}}}
        self.manifest: dict[str, dict] = {}
        # What the mirror holds: {"root/path": {"size", "mtime"}}
        self.stored: dict[str, dict] = {}
        self._load()

    # ------------------------------------------------------------------ state
    def _load(self) -> None:
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data, dict):
            self.stored = data.get("stored") or {}
            self.manifest = {
                name: {"kind": r["kind"], "files": {p: _Entry(*v) for p, v in r["files"].items()}}
                for name, r in (data.get("manifest") or {}).items()
            }

    def _save(self) -> None:
        data = {
            "stored": self.stored,
            "manifest": {name: {"kind": r["kind"], "files": {p: [e.size, e.mtime] for p, e in r["files"].items()}}
                         for name, r in self.manifest.items()},
        }
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(self._state_file, json.dumps(data).encode("utf-8"))

    def _accepted(self, kind: str, rel: str, size: int) -> bool:
        return (_safe_rel(rel) and not is_ignored_path(rel) and allowed_ext(kind, rel)
                and 0 <= size <= self.max_bytes)

    # ------------------------------------------------------------------ protocol
    def receive_manifest(self, data: object) -> dict:
        roots = data.get("roots") if isinstance(data, dict) else None
        if not isinstance(roots, list):
            raise PushError(400, "expected {\"roots\": [...]}")
        manifest: dict[str, dict] = {}
        need: list[dict[str, str]] = []
        rejected = 0
        total = 0
        for root in roots:
            name = root.get("name") if isinstance(root, dict) else None
            kind = root.get("kind") if isinstance(root, dict) else None
            files = root.get("files") if isinstance(root, dict) else None
            if (not isinstance(name, str) or not _ROOT_NAME.match(name) or name in (".", "..")
                    or kind not in _KINDS or not isinstance(files, list) or name in manifest):
                raise PushError(400, "each root needs a unique name [A-Za-z0-9._-], a kind (code|docs|chat) and files")
            accepted: dict[str, _Entry] = {}
            for f in files:
                total += 1
                if total > MAX_FILES:
                    raise PushError(413, f"more than {MAX_FILES} files")
                rel = f.get("path") if isinstance(f, dict) else None
                size = f.get("size") if isinstance(f, dict) else None
                mtime = f.get("mtime") if isinstance(f, dict) else None
                if (not isinstance(rel, str) or isinstance(size, bool) or not isinstance(size, int)
                        or isinstance(mtime, bool) or not isinstance(mtime, (int, float))
                        or not self._accepted(kind, rel, size)):
                    rejected += 1
                    continue
                accepted[rel] = _Entry(size, float(mtime))
                have = self.stored.get(f"{name}/{rel}")
                if not have or have.get("size") != size or have.get("mtime") != float(mtime) \
                        or not (self.dir / name / rel).is_file():
                    need.append({"root": name, "path": rel})
            manifest[name] = {"kind": kind, "files": accepted}
        self.manifest = manifest
        self._save()
        return {"need": need, "rejected": rejected}

    def receive_file(self, root: str, rel: str, body: bytes, mtime: float | None) -> None:
        entry = self.manifest.get(root, {}).get("files", {}).get(rel)
        if entry is None:
            raise PushError(400, "not in the current manifest (or rejected by it)")
        if len(body) > self.max_bytes:
            raise PushError(413, "file too large")
        if len(body) != entry.size:
            raise PushError(409, "size differs from the manifest")
        mirror_root = (self.dir / root).resolve()
        target = (mirror_root / rel).resolve()
        if mirror_root not in target.parents:
            raise PushError(400, "unsafe path")
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(target, body)
        # The manifest's mtime is the reference, so the next identical manifest asks for nothing.
        # (X-Mtime is informational; ``mtime`` is accepted for symmetry with the client.)
        self.stored[f"{root}/{rel}"] = {"size": entry.size, "mtime": entry.mtime}
        self._save()

    def commit(self, index) -> SyncReport:
        """Drop what the manifest no longer lists, then re-index the mirror."""
        keep = {f"{name}/{rel}" for name, r in self.manifest.items() for rel in r["files"]}
        if self.dir.is_dir():
            for dirpath, _dirs, files in os.walk(self.dir, topdown=False):
                for fname in files:
                    full = Path(dirpath) / fname
                    key = full.relative_to(self.dir).as_posix()
                    if key not in keep:
                        full.unlink(missing_ok=True)
                        self.stored.pop(key, None)
                if Path(dirpath) != self.dir and not os.listdir(dirpath):
                    os.rmdir(dirpath)
        for key in [k for k in self.stored if k not in keep]:
            del self.stored[key]
        self._save()

        syncer = KnowledgeSync(self.cfg, index)
        report = SyncReport()
        seen: set[str] = set()
        for name, r in self.manifest.items():
            root_dir = self.dir / name
            if root_dir.is_dir():
                syncer._walk(root_dir, f"pc:{name}", r["kind"], seen, report)
        syncer._remove_unseen("pc:", seen, report)
        return report


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
