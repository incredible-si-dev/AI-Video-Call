"""SQLite-backed knowledge index: FTS5 for words, float32 BLOBs for brute-force cosine."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

from .embedder import Embedder
from .textutil import significant_terms, tokens
from .types import Document, Hit

_CANDIDATES = 50
_SOURCES = ("code", "docs", "chat", "calls")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    path TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT NOT NULL,
    text TEXT NOT NULL, fingerprint TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, idx INTEGER NOT NULL, source TEXT NOT NULL,
    text TEXT NOT NULL, start_line INTEGER, end_line INTEGER,
    authors TEXT NOT NULL, timestamp TEXT, private INTEGER NOT NULL, vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(norm);
"""


class KnowledgeIndex:
    def __init__(self, db_path: str | Path, embedder: Embedder):
        self._embedder = embedder
        self._lock = threading.RLock()
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._mat: np.ndarray | None = None
        self._ids: list[int] = []
        self._srcs: list[str] = []
        with self._lock:
            self._conn.executescript(_SCHEMA)
            row = self._conn.execute("SELECT value FROM meta WHERE key = 'embedder_id'").fetchone()
            if row is not None and row[0] != embedder.id:
                self._wipe()
            with self._conn:
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES('embedder_id', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (embedder.id,),
                )

    # -- writes ---------------------------------------------------------
    def _wipe(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks_fts")
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM documents")
        self._mat = None

    def _delete_locked(self, path: str) -> None:
        ids = [r[0] for r in self._conn.execute("SELECT id FROM chunks WHERE path = ?", (path,))]
        self._conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
        self._conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
        self._conn.execute("DELETE FROM documents WHERE path = ?", (path,))

    def fingerprint(self, path: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT fingerprint FROM documents WHERE path = ?", (path,)).fetchone()
            return row[0] if row else None

    def upsert(self, doc: Document) -> bool:
        with self._lock:
            if self.fingerprint(doc.path) == doc.fingerprint:
                return False
            if doc.chunks:
                vecs = np.asarray(self._embedder.embed([c.text for c in doc.chunks]), dtype=np.float32)
            else:
                vecs = np.zeros((0, self._embedder.dim), dtype=np.float32)
            if vecs.shape != (len(doc.chunks), self._embedder.dim):
                raise ValueError("embedder returned an unexpected shape")
            with self._conn:
                self._delete_locked(doc.path)
                self._conn.execute(
                    "INSERT INTO documents(path, source, title, text, fingerprint) VALUES(?,?,?,?,?)",
                    (doc.path, doc.source, doc.title, doc.text, doc.fingerprint),
                )
                for idx, (chunk, vec) in enumerate(zip(doc.chunks, vecs)):
                    cur = self._conn.execute(
                        "INSERT INTO chunks(path, idx, source, text, start_line, end_line, authors, "
                        "timestamp, private, vec) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (
                            doc.path, idx, doc.source, chunk.text, chunk.start_line, chunk.end_line,
                            json.dumps(list(chunk.authors)), chunk.timestamp, int(chunk.private),
                            np.ascontiguousarray(vec, dtype=np.float32).tobytes(),
                        ),
                    )
                    norm = " ".join(tokens(f"{doc.path} {doc.title} {chunk.text}"))
                    self._conn.execute(
                        "INSERT INTO chunks_fts(rowid, norm) VALUES(?, ?)", (cur.lastrowid, norm)
                    )
            self._mat = None
            return True

    def delete(self, path: str) -> None:
        with self._lock:
            with self._conn:
                self._delete_locked(path)
            self._mat = None

    # -- reads ----------------------------------------------------------
    def paths(self, prefix: str = "") -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT path FROM documents WHERE substr(path, 1, ?) = ? ORDER BY path",
                (len(prefix), prefix),
            ).fetchall()
            return [r[0] for r in rows]

    def read(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT text FROM documents WHERE path = ?", (path,)).fetchone()
        if row is None:
            return None
        text = row[0]
        if start_line is None and end_line is None:
            return text
        lines = text.splitlines()
        start = max(1, start_line if start_line is not None else 1)
        end = min(len(lines), end_line if end_line is not None else len(lines))
        if end < start:
            return ""
        return "\n".join(lines[start - 1 : end])

    def stats(self) -> dict[str, int]:
        with self._lock:
            out = {s: 0 for s in _SOURCES}
            for src, n in self._conn.execute("SELECT source, COUNT(*) FROM documents GROUP BY source"):
                out[src] = n
            out["chunks"] = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- search ---------------------------------------------------------
    def _matrix(self) -> np.ndarray:
        if self._mat is None:
            rows = self._conn.execute("SELECT id, source, vec FROM chunks ORDER BY id").fetchall()
            self._ids = [r[0] for r in rows]
            self._srcs = [r[1] for r in rows]
            if rows:
                self._mat = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
            else:
                self._mat = np.zeros((0, self._embedder.dim), dtype=np.float32)
        return self._mat

    def search(
        self,
        query: str,
        sources: Sequence[str] | None = None,
        k: int = 4,
        min_score: float = 0.3,
    ) -> list[Hit]:
        terms = significant_terms(query)
        if not terms or k <= 0:
            return []
        src_list = list(sources) if sources is not None else None
        if src_list is not None and not src_list:
            return []
        with self._lock:
            qvec = np.asarray(self._embedder.embed([query]), dtype=np.float32)[0]
            cand: set[int] = set()

            # Terms are alphanumeric only, so quoting them makes the MATCH string safe.
            match = " OR ".join('"' + t + '"' for t in terms)
            sql = (
                "SELECT chunks_fts.rowid FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ?"
            )
            params: list = [match]
            if src_list is not None:
                sql += " AND c.source IN (%s)" % ",".join("?" * len(src_list))
                params += src_list
            sql += " ORDER BY bm25(chunks_fts) LIMIT ?"
            params.append(_CANDIDATES)
            try:
                cand.update(r[0] for r in self._conn.execute(sql, params))
            except sqlite3.OperationalError:
                pass  # should not happen; the vector side still answers

            mat = self._matrix()
            if len(mat):
                sims = mat @ qvec
                if src_list is not None:
                    allowed = set(src_list)
                    mask = np.fromiter((s in allowed for s in self._srcs), dtype=bool, count=len(self._srcs))
                    sims = np.where(mask, sims, -np.inf)
                n = min(_CANDIDATES, len(sims))
                top = np.argpartition(-sims, n - 1)[:n]
                cand.update(self._ids[int(i)] for i in top if np.isfinite(sims[int(i)]))

            if not cand:
                return []
            ids = sorted(cand)
            rows = self._conn.execute(
                "SELECT c.id, c.path, c.source, c.text, c.start_line, c.end_line, c.authors, "
                "c.timestamp, c.private, c.vec, d.title FROM chunks c JOIN documents d ON d.path = c.path "
                "WHERE c.id IN (%s)" % ",".join("?" * len(ids)),
                ids,
            ).fetchall()

        termset = set(terms)
        scored: list[tuple[float, int, Hit]] = []
        for cid, path, source, text, sl, el, authors, ts, private, vec, title in rows:
            present = termset & set(tokens(f"{path} {title} {text}"))
            lexical = len(present) / len(termset)
            semantic = max(0.0, float(np.dot(np.frombuffer(vec, dtype=np.float32), qvec)))
            score = 0.5 * lexical + 0.5 * semantic
            if score < min_score:
                continue
            hit = Hit(
                path=path, source=source, title=title, text=text, score=score,
                start_line=sl, end_line=el, authors=tuple(json.loads(authors)),
                timestamp=ts, private=bool(private),
            )
            scored.append((score, cid, hit))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [h for _, _, h in scored[:k]]
