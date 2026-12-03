"""Read-only search over the owner's code, documents and exported chat history."""
from .chat_import import Message, parse_chat
from .chunking import chunk_code, chunk_messages, chunk_prose, document_from_text
from .embedder import Embedder, HashEmbedder
from .index import KnowledgeIndex
from .loaders import CHAT_EXTS, CODE_EXTS, DOC_EXTS, allowed_ext, load_text
from .sync import KnowledgeSync, SyncReport, open_index
from .types import Chunk, Document, Hit

__all__ = [
    "CHAT_EXTS", "CODE_EXTS", "DOC_EXTS", "Chunk", "Document", "Embedder", "HashEmbedder", "Hit",
    "KnowledgeIndex", "KnowledgeSync", "Message", "SyncReport", "allowed_ext", "chunk_code",
    "chunk_messages", "chunk_prose", "document_from_text", "load_text", "open_index", "parse_chat",
]
