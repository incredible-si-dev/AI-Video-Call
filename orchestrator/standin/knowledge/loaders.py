"""Turn raw file bytes into text. Never raises; returns None when there is nothing usable."""
from __future__ import annotations

import io
import logging
from pathlib import PurePosixPath

import docx
from pypdf import PdfReader

log = logging.getLogger(__name__)

DOC_EXTS = {".pdf", ".docx", ".md", ".txt"}
CODE_EXTS = {
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".java", ".kt", ".kts", ".scala",
    ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".cs", ".swift", ".m", ".mm",
    ".rb", ".php", ".lua", ".pl", ".r", ".dart", ".sql", ".sh", ".bash", ".zsh", ".ps1", ".bat",
    ".cmd", ".gradle", ".cmake", ".proto", ".graphql", ".vue", ".svelte", ".html", ".htm", ".css",
    ".scss", ".sass", ".less", ".xml", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".md", ".rst", ".txt",
}
CODE_NAMES = {"dockerfile", "makefile", "cmakelists.txt"}
CHAT_EXTS = {".json", ".txt"}


def _ext(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).suffix.lower()


def allowed_ext(kind: str, name: str) -> bool:
    ext = _ext(name)
    if kind == "code":
        base = PurePosixPath(name.replace("\\", "/")).name.lower()
        return ext in CODE_EXTS or base in CODE_NAMES
    if kind == "docs":
        return ext in DOC_EXTS
    if kind == "chat":
        return ext in CHAT_EXTS
    return False


def _pdf_text(raw: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _docx_text(raw: bytes) -> str:
    document = docx.Document(io.BytesIO(raw))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)
    return "\n".join(parts)


def load_text(name: str, raw: bytes) -> str | None:
    try:
        ext = _ext(name)
        if ext == ".pdf":
            return _pdf_text(raw)
        if ext == ".docx":
            return _docx_text(raw)
        if b"\x00" in raw:
            return None
        return raw.decode("utf-8-sig", errors="replace")
    except Exception as exc:  # corrupt or unsupported file
        log.warning("could not read %s: %s", name, type(exc).__name__)
        return None
