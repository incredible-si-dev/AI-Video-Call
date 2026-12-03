"""Split text into searchable chunks and build ``Document`` objects."""
from __future__ import annotations

import hashlib
from typing import Sequence

from .chat_import import Message
from .secrets import redact
from .types import Chunk, Document

CHUNKER_VERSION = "chunk-v1"

CODE_LINES = 60
CODE_OVERLAP = 10
PROSE_CHARS = 1200
CHAT_MESSAGES = 12
CHAT_CHARS = 1500


def chunk_code(text: str) -> list[Chunk]:
    lines = text.splitlines()
    n = len(lines)
    out: list[Chunk] = []
    start = 0
    while start < n:
        end = min(start + CODE_LINES, n)
        body = "\n".join(lines[start:end])
        if body.strip():
            out.append(Chunk(body, start + 1, end))
        if end >= n:
            break
        start = end - CODE_OVERLAP
    return out


def _prose_units(text: str) -> list[tuple[str, int, int]]:
    """Paragraphs as (text, start_line, end_line); oversized ones are split."""
    units: list[tuple[str, int, int]] = []
    para: list[tuple[int, str]] = []

    def close() -> None:
        if not para:
            return
        body = "\n".join(t for _, t in para)
        if len(body) <= PROSE_CHARS:
            units.append((body, para[0][0], para[-1][0]))
        else:
            group: list[tuple[int, str]] = []
            size = 0
            for no, line in para:
                pieces = [line[i : i + PROSE_CHARS] for i in range(0, len(line), PROSE_CHARS)] or [""]
                for piece in pieces:
                    if group and size + len(piece) + 1 > PROSE_CHARS:
                        units.append(("\n".join(t for _, t in group), group[0][0], group[-1][0]))
                        group, size = [], 0
                    group.append((no, piece))
                    size += len(piece) + 1
            if group:
                units.append(("\n".join(t for _, t in group), group[0][0], group[-1][0]))
        para.clear()

    for no, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            para.append((no, line))
        else:
            close()
    close()
    return units


def chunk_prose(text: str) -> list[Chunk]:
    out: list[Chunk] = []
    parts: list[str] = []
    start = end = 0
    size = 0
    for body, s, e in _prose_units(text):
        if parts and size + 2 + len(body) > PROSE_CHARS:
            out.append(Chunk("\n\n".join(parts), start, end))
            parts, size = [], 0
        if not parts:
            start = s
        parts.append(body)
        size += len(body) + (2 if size else 0)
        end = e
    if parts:
        out.append(Chunk("\n\n".join(parts), start, end))
    return out


def render_message(m: Message) -> str:
    head = f"[{m.timestamp}] " if m.timestamp else ""
    return f"{head}{m.author}: {m.text}"


def chunk_messages(messages: Sequence[Message], owner_names: Sequence[str]) -> list[Chunk]:
    owners = {n.strip().lower() for n in owner_names if n.strip()}
    out: list[Chunk] = []
    window: list[Message] = []
    size = 0

    def flush() -> None:
        nonlocal window, size
        if not window:
            return
        authors = tuple(dict.fromkeys(m.author for m in window))
        private = any(a.strip().lower() not in owners for a in authors)
        out.append(
            Chunk(
                text="\n".join(render_message(m) for m in window),
                authors=authors,
                timestamp=window[0].timestamp,
                private=private,
            )
        )
        window, size = [], 0

    for m in messages:
        line_len = len(render_message(m)) + 1
        if window and (len(window) >= CHAT_MESSAGES or size + line_len > CHAT_CHARS):
            flush()
        window.append(m)
        size += line_len
    flush()
    return out


def fingerprint_text(text: str, source: str) -> str:
    h = hashlib.sha256()
    h.update(f"{CHUNKER_VERSION}\0{source}\0".encode())
    h.update(text.encode("utf-8", errors="replace"))
    return h.hexdigest()


def document_from_redacted(path: str, source: str, title: str, text: str) -> Document:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks = chunk_code(text) if source == "code" else chunk_prose(text)
    return Document(path, source, title, text, tuple(chunks), fingerprint_text(text, source))


def document_from_text(path: str, source: str, title: str, text: str) -> Document:
    redacted, _ = redact(text)
    return document_from_redacted(path, source, title, redacted)
