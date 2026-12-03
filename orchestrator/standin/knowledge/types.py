"""Plain data types shared across the knowledge package."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    start_line: int | None = None
    end_line: int | None = None
    authors: tuple[str, ...] = ()  # chat chunks: who wrote the messages
    timestamp: str | None = None  # ISO time of the first message in the chunk
    private: bool = False  # chat text written by anyone other than the owner


@dataclass(frozen=True)
class Document:
    path: str  # unique id and display path
    source: str  # "code" | "docs" | "chat" | "calls"
    title: str
    text: str  # full text, already redacted
    chunks: tuple[Chunk, ...]
    fingerprint: str  # changes when content changes


@dataclass(frozen=True)
class Hit:
    path: str
    source: str
    title: str
    text: str
    score: float
    start_line: int | None
    end_line: int | None
    authors: tuple[str, ...]
    timestamp: str | None
    private: bool
