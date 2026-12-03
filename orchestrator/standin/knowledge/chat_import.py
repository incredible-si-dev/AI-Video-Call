"""Parse exported chat history (Telegram Desktop JSON, Slack day files, plain text)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Mapping


@dataclass(frozen=True)
class Message:
    author: str
    timestamp: str | None
    text: str


def _stem(name: str) -> str:
    p = PurePosixPath(name.replace("\\", "/"))
    return p.stem or p.name or "chat"


def _flatten_telegram_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def _telegram_chat(chat: Mapping[str, Any], fallback: str) -> tuple[str, list[Message]]:
    title = str(chat.get("name") or fallback)
    out: list[Message] = []
    for m in chat.get("messages") or []:
        if not isinstance(m, Mapping) or m.get("type", "message") != "message":
            continue
        text = _flatten_telegram_text(m.get("text")).strip()
        if not text:
            continue
        author = str(m.get("from") or m.get("from_id") or "unknown")
        date = m.get("date")
        out.append(Message(author, str(date) if date else None, text))
    return title, out


def _slack_day(name: str, items: list, user_map: Mapping[str, str] | None) -> tuple[str, list[Message]]:
    parent = PurePosixPath(name.replace("\\", "/")).parent.name
    title = parent or _stem(name)
    out: list[Message] = []
    for m in items:
        if not isinstance(m, Mapping):
            continue
        text = str(m.get("text") or "").strip()
        if not text:
            continue
        profile = m.get("user_profile") if isinstance(m.get("user_profile"), Mapping) else {}
        user = str(m.get("user") or "")
        author = (
            profile.get("real_name")
            or (user_map or {}).get(user)
            or user
            or str(m.get("username") or "unknown")
        )
        ts = None
        try:
            ts = datetime.fromtimestamp(float(m["ts"]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            pass
        out.append(Message(str(author), ts, text))
    return title, out


_BRACKET = re.compile(r"^\[(?P<ts>[^\]]+)\]\s*(?P<a>[^:\[\]]{1,60}):\s?(?P<t>.*)$")
_WHATSAPP = re.compile(
    r"^(?P<ts>\d{1,2}\.\d{1,2}\.\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?)\s+-\s+(?P<a>[^:]{1,60}):\s?(?P<t>.*)$"
)
_BARE = re.compile(r'^(?P<a>[^:\[\]{}"]{1,40}):\s(?P<t>.*)$')


def _plain(text: str) -> list[Message]:
    msgs: list[list] = []  # [author, ts, text]
    parsed_any = False
    for line in text.splitlines():
        m = _BRACKET.match(line) or _WHATSAPP.match(line) or _BARE.match(line)
        if m:
            parsed_any = True
            msgs.append([m["a"].strip(), m.groupdict().get("ts"), m["t"]])
        elif line.strip():
            if msgs:
                msgs[-1][2] += "\n" + line
            elif parsed_any is False:
                msgs.append(["unknown", None, line])
    if not parsed_any:
        whole = text.strip()
        return [Message("unknown", None, whole)] if whole else []
    return [Message(a, ts, t.strip()) for a, ts, t in msgs if t.strip()]


def parse_chat(
    name: str, raw: bytes, user_map: Mapping[str, str] | None = None
) -> list[tuple[str, list[Message]]]:
    text = raw.decode("utf-8-sig", errors="replace")
    fallback = _stem(name)
    data: Any = None
    if text.lstrip()[:1] in ("{", "["):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
    if isinstance(data, Mapping):
        chats = data.get("chats")
        if isinstance(chats, Mapping) and isinstance(chats.get("list"), list):
            result = []
            for i, chat in enumerate(chats["list"]):
                if isinstance(chat, Mapping):
                    result.append(_telegram_chat(chat, f"{fallback}-{i + 1}"))
            return result
        if isinstance(data.get("messages"), list):
            return [_telegram_chat(data, fallback)]
    elif isinstance(data, list) and all(isinstance(x, Mapping) for x in data):
        if not data or any("ts" in x for x in data):
            return [_slack_day(name, data, user_map)]
    msgs = _plain(text)
    return [(fallback, msgs)] if msgs else []
