"""Read-only PC file agent (docs/protocol.md section 3)."""
from .server import FileAgent, FileAgentError, build_app

__all__ = ["FileAgent", "FileAgentError", "build_app"]
