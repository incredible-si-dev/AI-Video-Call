"""Keep secrets out of the knowledge index and out of the bot's mouth.

Two layers: files that are secrets by name are never read (``is_secret_path``),
and anything that still looks like a credential inside ordinary files is
replaced before it is indexed, shown to the LLM, or spoken (``redact``).
"""
from __future__ import annotations

import re
from fnmatch import fnmatch
from pathlib import PurePath

REDACTED = "[REDACTED]"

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


_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)", re.S
)

_TOKENS = re.compile(
    r"""(?x)
    \b(?:
        sk-[A-Za-z0-9_-]{20,}                       # OpenAI-style keys
      | github_pat_[A-Za-z0-9_]{20,}
      | gh[pousr]_[A-Za-z0-9]{30,}
      | glpat-[A-Za-z0-9_-]{20,}
      | hf_[A-Za-z0-9]{30,}
      | xox[baprs]-[A-Za-z0-9-]{10,}                # Slack
      | (?:AKIA|ASIA)[0-9A-Z]{16}                   # AWS access key id
      | AIza[0-9A-Za-z_-]{35}                       # Google API key
      | [sr]k_(?:live|test)_[A-Za-z0-9]{20,}        # Stripe
      | \d{8,10}:[A-Za-z0-9_-]{35}                  # Telegram bot token
      | eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}   # JWT
    )"""
)

_KEY_NAME = r"[\w.-]*(?:password|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key|auth[_-]?key|client[_-]?secret)[\w.-]*"

# key = "value"  /  key: 'value'  /  "key": "value"
_QUOTED_ASSIGN = re.compile(
    rf"""(?ix)(?P<head>["']?\b{_KEY_NAME}["']?\s*[:=]\s*)(?P<q>["'])(?P<val>[^"'\n]{{4,}})(?P=q)"""
)
# KEY=value with a value that looks like a generated credential.
_BARE_ASSIGN = re.compile(rf"(?i)(?P<head>\b{_KEY_NAME}\s*[:=]\s*)(?P<val>[A-Za-z0-9+/=_\-]{{12,}})")
_URL_CREDS = re.compile(r"(?P<head>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<val>[^\s/@]+)(?=@)")


def _looks_generated(value: str) -> bool:
    return any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


def redact(text: str) -> tuple[str, int]:
    """Replace credential-looking content. Returns the new text and the number of replacements."""
    count = 0

    def bump(replacement: str) -> str:
        nonlocal count
        count += 1
        return replacement

    text = _PRIVATE_KEY.sub(lambda m: bump(REDACTED), text)
    text = _TOKENS.sub(lambda m: bump(REDACTED), text)
    text = _QUOTED_ASSIGN.sub(lambda m: bump(f"{m['head']}{m['q']}{REDACTED}{m['q']}"), text)
    text = _BARE_ASSIGN.sub(
        lambda m: bump(f"{m['head']}{REDACTED}") if _looks_generated(m["val"]) else m[0], text
    )
    text = _URL_CREDS.sub(lambda m: bump(f"{m['head']}{REDACTED}"), text)
    return text, count
