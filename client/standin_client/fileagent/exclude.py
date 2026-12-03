"""Secret / ignored path rules.

KEEP IN SYNC with orchestrator/standin/knowledge/secrets.py: the constants and the
``is_secret_path`` / ``is_ignored_path`` functions below are a verbatim copy (the client ships
separately from the orchestrator, so it cannot import them). Change both together.
"""
from __future__ import annotations

from fnmatch import fnmatch
from pathlib import PurePath

# Matched against the lower-cased file name.
SECRET_FILE_PATTERNS: tuple[str, ...] = (
    ".env", ".env.*", "*.env",
    "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "*.kdbx", "*.ppk", "*.ovpn",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    ".npmrc", ".pypirc", ".netrc", "_netrc", ".git-credentials", ".htpasswd",
    "credentials", "credentials.*", "*credentials*.json",
    "secrets.*", "*secret*.json", "*secret*.yml", "*secret*.yaml",
    "service-account*.json", "*.tfvars", "*.tfstate", "*.tfstate.*", "wallet.dat",
)

# A file anywhere below one of these directories is treated as a secret.
SECRET_DIRS: frozenset[str] = frozenset(
    {".ssh", ".aws", ".gnupg", ".azure", ".kube", ".docker", "secrets", ".secrets"}
)

# Not secret, just never worth indexing.
IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache",
     ".mypy_cache", ".idea", ".vs", ".vscode", "dist", "build", "target", "bin", "obj",
     ".next", ".gradle", "Library", "Temp"}
)


def is_secret_path(path: str | PurePath) -> bool:
    """True if the path is a credential file by name or location."""
    parts = [p.lower() for p in PurePath(str(path).replace("\\", "/")).parts]
    if not parts:
        return False
    if any(p in SECRET_DIRS for p in parts[:-1]):
        return True
    name = parts[-1]
    return any(fnmatch(name, pat) for pat in SECRET_FILE_PATTERNS)


def is_ignored_path(path: str | PurePath) -> bool:
    """True if the path is a secret or sits in a directory that is never indexed."""
    if is_secret_path(path):
        return True
    parts = PurePath(str(path).replace("\\", "/")).parts
    return any(p in IGNORED_DIRS for p in parts[:-1])
