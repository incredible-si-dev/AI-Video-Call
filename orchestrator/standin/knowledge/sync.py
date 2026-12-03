"""Pull the owner's code, documents and chats into the knowledge index."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

import httpx

from ..config import Config
from .chat_import import Message, parse_chat
from .chunking import CHUNKER_VERSION, chunk_messages, document_from_redacted, render_message
from .embedder import Embedder, HashEmbedder
from .index import KnowledgeIndex
from .loaders import allowed_ext, load_text
from .secrets import is_ignored_path, is_secret_path, redact
from .types import Document

log = logging.getLogger(__name__)

_KINDS = {"code": "code", "docs": "docs", "chat": "chat"}
_GIT_TIMEOUT_S = 300


@dataclass
class SyncReport:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    skipped_secret: int = 0
    skipped_other: int = 0
    redactions: int = 0
    errors: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def open_index(cfg: Config, embedder: Embedder | None = None) -> KnowledgeIndex:
    db = cfg.path(cfg.knowledge.data_dir) / "index.sqlite"
    if embedder is None:
        from ..engines import build_embedder  # lazy: engines import the knowledge package

        embedder = build_embedder(cfg)
    return KnowledgeIndex(db, embedder)


def _safe_segment(s: object) -> bool:
    return (
        isinstance(s, str)
        and s not in ("", ".", "..")
        and "/" not in s
        and "\\" not in s
        and ":" not in s
    )


def _safe_rel(p: object) -> bool:
    if not isinstance(p, str) or not p or p.startswith("/") or "\\" in p:
        return False
    if re.match(r"^[A-Za-z]:", p):
        return False
    return all(seg not in ("", ".", "..") for seg in p.split("/"))


class KnowledgeSync:
    def __init__(
        self,
        cfg: Config,
        index: KnowledgeIndex,
        *,
        http_client: httpx.Client | None = None,
        github_base: str = "https://github.com",
        git: str = "git",
    ):
        self.cfg = cfg
        self.index = index
        self._http = http_client
        self._github_base = github_base.rstrip("/")
        self._git = git
        self._data_dir = cfg.path(cfg.knowledge.data_dir)
        self._max_bytes = int(cfg.knowledge.max_file_mb * 1024 * 1024)

    # -- public ----------------------------------------------------------
    def run(self) -> SyncReport:
        t0 = time.monotonic()
        report = SyncReport()
        kn = self.cfg.knowledge
        try:
            self._data_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            report.errors.append(f"data dir: {self._scrub(str(exc))}")

        # GitHub
        seen: set[str] = set()
        all_ok = True
        for repo in kn.github.repos:
            owner, _, name = repo.partition("/")
            prefix = f"github:{owner}/{name}/"
            ok = self._guarded(f"github {repo}", report, lambda: self._sync_repo(owner, name, seen, report))
            all_ok &= ok
            if ok:
                self._remove_unseen(prefix, seen, report)
        if all_ok:
            self._remove_unseen("github:", seen, report)

        # PC agent
        if kn.pc_agent.url:
            seen = set()
            if self._guarded("pc agent", report, lambda: self._sync_pc(seen, report)):
                self._remove_unseen("pc:", seen, report)

        # Server folders
        seen = set()
        all_ok = True
        for folder in kn.server_folders:
            name = folder.name or Path(folder.path).name or "folder"
            prefix = f"server:{name}/"
            ok = self._guarded(
                f"server folder {name}", report, lambda: self._sync_folder(folder, name, seen, report)
            )
            all_ok &= ok
            if ok:
                self._remove_unseen(prefix, seen, report)
        if all_ok:
            self._remove_unseen("server:", seen, report)

        report.duration_s = round(time.monotonic() - t0, 3)
        return report

    # -- helpers ---------------------------------------------------------
    def _token(self) -> str:
        return self.cfg.secrets.github_token

    def _scrub(self, text: str) -> str:
        for secret in (self._token(), self.cfg.secrets.pc_agent_token):
            if not secret:
                continue
            text = text.replace(secret, "***")
            if secret == self._token():
                b64 = base64.b64encode(f"x-access-token:{secret}".encode()).decode()
                text = text.replace(b64, "***")
        return text

    def _guarded(self, what: str, report: SyncReport, fn) -> bool:
        try:
            fn()
            return True
        except Exception as exc:
            log.warning("sync of %s failed: %s", what, type(exc).__name__)
            report.errors.append(f"{what}: {self._scrub(str(exc) or type(exc).__name__)}")
            return False

    def _remove_unseen(self, prefix: str, seen: set[str], report: SyncReport) -> None:
        for path in self.index.paths(prefix):
            if path not in seen:
                self.index.delete(path)
                report.removed += 1

    def _accept(self, rel: str, size: int, kind: str, report: SyncReport) -> bool:
        if is_ignored_path(rel):
            if is_secret_path(rel):
                report.skipped_secret += 1
            else:
                report.skipped_other += 1
            return False
        if not allowed_ext(kind, rel) or size > self._max_bytes:
            report.skipped_other += 1
            return False
        return True

    @staticmethod
    def _fingerprint(raw: bytes) -> str:
        return hashlib.sha256(raw).hexdigest() + ":" + CHUNKER_VERSION

    def _store(self, doc: Document, report: SyncReport) -> None:
        existed = self.index.fingerprint(doc.path) is not None
        if self.index.upsert(doc):
            if existed:
                report.updated += 1
            else:
                report.added += 1
        else:
            report.unchanged += 1

    def _ingest(self, path: str, rel: str, raw: bytes, kind: str, seen: set[str], report: SyncReport) -> None:
        """Index one file's bytes under ``path``. Keeps old documents on failure."""
        title = PurePosixPath(rel).name
        fp = self._fingerprint(raw)
        source = _KINDS[kind]
        try:
            if kind != "chat":
                seen.add(path)
                if self.index.fingerprint(path) == fp:
                    report.unchanged += 1
                    return
                text = load_text(rel, raw)
                if text is None or not text.strip():
                    report.skipped_other += 1
                    return
                redacted, n = redact(text)
                report.redactions += n
                doc = document_from_redacted(path, source, title, redacted)
                self._store(Document(doc.path, doc.source, doc.title, doc.text, doc.chunks, fp), report)
                return

            if self.index.fingerprint(path) == fp:
                seen.add(path)
                report.unchanged += 1
                return
            chats = [(t, m) for t, m in parse_chat(rel, raw) if m]
            if not chats:
                report.skipped_other += 1
                return
            for chat_title, messages in chats:
                clean = []
                for m in messages:
                    text, n = redact(m.text)
                    report.redactions += n
                    clean.append(Message(m.author, m.timestamp, text))
                doc_path = path if len(chats) == 1 else f"{path}#{chat_title}"
                seen.add(doc_path)
                if self.index.fingerprint(doc_path) == fp:
                    report.unchanged += 1
                    continue
                doc = Document(
                    path=doc_path,
                    source=source,
                    title=chat_title,
                    text="\n".join(render_message(m) for m in clean),
                    chunks=tuple(chunk_messages(clean, self.cfg.knowledge.owner_names)),
                    fingerprint=fp,
                )
                self._store(doc, report)
        except Exception as exc:
            seen.update(p for p in self.index.paths(path) if p == path or p.startswith(path + "#"))
            report.errors.append(f"{path}: {self._scrub(str(exc) or type(exc).__name__)}")

    # -- local trees (server folders, GitHub mirrors) ---------------------
    def _walk(self, root: Path, base: str, kind: str, seen: set[str], report: SyncReport) -> None:
        root_real = os.path.realpath(root)

        def inside(p: str) -> bool:
            real = os.path.realpath(p)
            return real == root_real or real.startswith(root_real + os.sep)

        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            rel_dir = "" if rel_dir == "." else rel_dir
            keep = []
            for d in sorted(dirnames):
                rd = f"{rel_dir}/{d}" if rel_dir else d
                if is_secret_path(rd + "/_"):
                    report.skipped_secret += 1
                    continue
                full = os.path.join(dirpath, d)
                if is_ignored_path(rd + "/_") or os.path.islink(full) or not inside(full):
                    continue
                keep.append(d)
            dirnames[:] = keep
            for fname in sorted(filenames):
                rel = f"{rel_dir}/{fname}" if rel_dir else fname
                full = os.path.join(dirpath, fname)
                try:
                    if os.path.islink(full) and not inside(full):
                        report.skipped_other += 1
                        continue
                    if not os.path.isfile(full):
                        continue
                    if not self._accept(rel, os.path.getsize(full), kind, report):
                        continue
                    path = f"{base}/{rel}"
                    seen.add(path)
                    with open(full, "rb") as fh:
                        raw = fh.read()
                except OSError as exc:
                    report.errors.append(f"{base}/{rel}: {self._scrub(str(exc))}")
                    continue
                self._ingest(path, rel, raw, kind, seen, report)

    def _sync_folder(self, folder, name: str, seen: set[str], report: SyncReport) -> None:
        root = self.cfg.path(folder.path)
        if not root.is_dir():
            raise FileNotFoundError(f"folder not found: {folder.path}")
        self._walk(root, f"server:{name}", folder.kind, seen, report)

    # -- GitHub -----------------------------------------------------------
    def _git_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        token = self._token()
        if token:
            cred = base64.b64encode(f"x-access-token:{token}".encode()).decode()
            env["GIT_CONFIG_COUNT"] = "1"
            env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
            env["GIT_CONFIG_VALUE_0"] = "AUTHORIZATION: basic " + cred
        return env

    def _run_git(self, args: list[str], cwd: Path | None) -> None:
        try:
            proc = subprocess.run(
                [self._git, *args],
                cwd=str(cwd) if cwd else None,
                env=self._git_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_GIT_TIMEOUT_S,
            )
        except FileNotFoundError:
            raise RuntimeError("git executable not found") from None
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"git {args[0]} timed out") from None
        if proc.returncode != 0:
            detail = self._scrub((proc.stderr or proc.stdout or "").strip())
            raise RuntimeError(f"git {args[0]} failed: {detail[-500:]}")

    def _sync_repo(self, owner: str, name: str, seen: set[str], report: SyncReport) -> None:
        mirror = self._data_dir / "repos" / f"{owner}__{name}"
        if (mirror / ".git").is_dir():
            self._run_git(["fetch", "--depth", "1", "origin"], mirror)
            self._run_git(["reset", "--hard", "FETCH_HEAD"], mirror)
        else:
            if mirror.exists():
                shutil.rmtree(mirror, ignore_errors=True)
            mirror.parent.mkdir(parents=True, exist_ok=True)
            self._run_git(
                ["clone", "--depth", "1", f"{self._github_base}/{owner}/{name}.git", str(mirror)], None
            )
        self._walk(mirror, f"github:{owner}/{name}", "code", seen, report)

    # -- PC agent -----------------------------------------------------------
    def _sync_pc(self, seen: set[str], report: SyncReport) -> None:
        pc = self.cfg.knowledge.pc_agent
        url = pc.url.rstrip("/")
        headers = {"Authorization": f"Bearer {self.cfg.secrets.pc_agent_token}"}
        client = self._http or httpx.Client(timeout=pc.timeout_s)
        try:
            resp = client.get(f"{url}/v1/manifest", headers=headers)
            resp.raise_for_status()
            manifest = resp.json()
            roots = manifest.get("roots") if isinstance(manifest, dict) else None
            if not isinstance(roots, list):
                raise ValueError("manifest has no roots list")

            state_file = self._data_dir / "pc_state.json"
            try:
                old_state = json.loads(state_file.read_text(encoding="utf-8"))
                if not isinstance(old_state, dict):
                    old_state = {}
            except (OSError, ValueError):
                old_state = {}
            new_state: dict[str, dict] = {}

            for root in roots:
                self._pc_root(client, url, headers, root, old_state, new_state, seen, report)

            for key in set(old_state) - set(new_state):
                try:
                    (self._data_dir / "pc" / key).unlink()
                except OSError:
                    pass
            state_file.write_text(json.dumps(new_state), encoding="utf-8")
        finally:
            if client is not self._http:
                client.close()

    def _pc_root(self, client, url, headers, root, old_state, new_state, seen, report) -> None:
        name = root.get("name") if isinstance(root, dict) else None
        kind = root.get("kind") if isinstance(root, dict) else None
        files = root.get("files") if isinstance(root, dict) else None
        if not _safe_segment(name) or kind not in _KINDS or not isinstance(files, list):
            report.errors.append("pc agent: rejected malformed root in manifest")
            return
        mirror_root = (self._data_dir / "pc" / name).resolve()
        for entry in files:
            rel = entry.get("path") if isinstance(entry, dict) else None
            size, mtime = (entry.get("size"), entry.get("mtime")) if isinstance(entry, dict) else (None, None)
            if (
                not _safe_rel(rel)
                or isinstance(size, bool) or not isinstance(size, (int, float))
                or isinstance(mtime, bool) or not isinstance(mtime, (int, float))
            ):
                report.errors.append(f"pc agent: rejected unsafe manifest entry in root {name}")
                continue
            if not self._accept(rel, size, kind, report):
                continue
            path = f"pc:{name}/{rel}"
            key = f"{name}/{rel}"
            prev = old_state.get(key)
            if (
                isinstance(prev, dict)
                and prev.get("size") == size
                and prev.get("mtime") == mtime
                and (not prev.get("indexed") or self.index.fingerprint(path) is not None)
            ):
                new_state[key] = prev
                if prev.get("indexed"):
                    seen.add(path)
                    report.unchanged += 1
                continue
            seen.add(path)
            try:
                resp = client.get(f"{url}/v1/file", params={"root": name, "path": rel}, headers=headers)
                resp.raise_for_status()
                raw = resp.content
                if len(raw) > self._max_bytes:
                    seen.discard(path)
                    report.skipped_other += 1
                    continue
                target = (mirror_root / rel).resolve()
                if mirror_root in target.parents:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw)
            except Exception as exc:
                report.errors.append(f"{path}: {self._scrub(str(exc) or type(exc).__name__)}")
                if prev is not None:
                    new_state[key] = prev
                continue
            before = len(report.errors)
            self._ingest(path, rel, raw, kind, seen, report)
            if len(report.errors) == before:
                new_state[key] = {
                    "size": size,
                    "mtime": mtime,
                    "indexed": self.index.fingerprint(path) is not None,
                }
