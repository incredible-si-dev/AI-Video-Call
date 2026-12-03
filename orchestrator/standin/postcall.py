"""After the call: summary, files on disk, delivery, and memory."""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
import smtplib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import httpx

from .config import Config
from .engines.base import LLMEngine, complete
from .engines.fake import SUMMARY_MARKER
from .pipeline.records import latency_stats
from .pipeline.session import CallSession
from .policy.disclosure import bot_name, owner_name

log = logging.getLogger(__name__)

_PART_CHARS = 24_000  # transcript characters per summarisation request
_TELEGRAM_LIMIT = 4000

_SUMMARY_PROMPT = (
    f"You write the {SUMMARY_MARKER} of a call that an AI stand-in attended for {{owner}}. "
    "Use only what the transcript says. Write these four sections in Markdown, each a short bullet "
    "list: '## Topics discussed', '## Questions asked', '## Action items', '## Items to follow up'. "
    "Say who asked or said something when the transcript makes it clear. Write 'None.' under a "
    "section with nothing to report. The stand-in never commits to anything, so list requests for "
    "commitments under follow-ups, not as agreed actions."
)
_MERGE_PROMPT = (
    f"Merge these partial notes into one {SUMMARY_MARKER} with the sections '## Topics discussed', "
    "'## Questions asked', '## Action items', '## Items to follow up'. Remove repeats."
)


@dataclass
class CallResult:
    call_id: str
    summary: str
    folder: Path | None = None
    delivered: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


async def summarise(llm: LLMEngine, transcript_md: str, cfg: Config) -> str:
    """LLM summary of the transcript; long calls are summarised in parts and merged."""
    if not transcript_md.strip():
        return "## Topics discussed\nNone. Nobody spoke.\n"
    system = _SUMMARY_PROMPT.replace("{owner}", owner_name(cfg))
    parts = _split(transcript_md, _PART_CHARS)
    notes = [
        await complete(llm, [{"role": "system", "content": system}, {"role": "user", "content": p}], 600)
        for p in parts
    ]
    if len(notes) == 1:
        return notes[0]
    return await complete(
        llm, [{"role": "system", "content": _MERGE_PROMPT}, {"role": "user", "content": "\n\n---\n\n".join(notes)}], 700
    )


def _split(text: str, size: int) -> list[str]:
    parts, current, length = [], [], 0
    for line in text.splitlines():
        if length + len(line) > size and current:
            parts.append("\n".join(current))
            current, length = [], 0
        current.append(line)
        length += len(line) + 1
    if current:
        parts.append("\n".join(current))
    return parts


def build_summary(session: CallSession, llm_summary: str, cfg: Config) -> str:
    """The LLM's summary plus the facts the code recorded itself, which do not
    depend on the model noticing them."""
    started = datetime.fromtimestamp(session.transcript.started, timezone.utc)
    duration = session.transcript.lines[-1].t if session.transcript.lines else 0.0
    out = [
        f"# Call summary: {started.strftime('%Y-%m-%d %H:%M')} UTC",
        f"Attended by {bot_name(cfg)} (AI stand-in) for {owner_name(cfg)}. "
        f"Duration about {int(duration // 60)} min {int(duration % 60)} s, {session.status()['turns']} participant turns.",
        "",
        llm_summary.strip(),
        "",
        "## Follow-ups noted by the stand-in",
        *([f"- {f}" for f in session.follow_ups] or ["None."]),
        "",
        "## Files and pages the stand-in opened",
        *([f"- {s}" for s in session.opened_sources] or ["None."]),
    ]
    server = latency_stats([m.eos_to_audio_ms for m in session.turn_metrics if m.eos_to_audio_ms is not None])
    if server.get("count"):
        out += ["", "## Response time",
                f"End of speech to first audio: median {server['median_ms']} ms, p90 {server['p90_ms']} ms "
                f"over {server['count']} turns (server side)."]
    return "\n".join(out) + "\n"


def save_call(session: CallSession, summary_md: str, cfg: Config) -> Path:
    started = datetime.fromtimestamp(session.transcript.started, timezone.utc)
    folder = cfg.path(cfg.postcall.calls_dir) / started.strftime("%Y-%m-%d") / f"{started.strftime('%H%M%S')}_{session.id}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.md").write_text(summary_md, encoding="utf-8")
    metrics = {"call": session.id, "status": session.status(), "turns": [m.to_dict() for m in session.turn_metrics]}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if cfg.postcall.save_transcript:
        (folder / "transcript.md").write_text(session.transcript.to_markdown(bot_name(cfg)) + "\n", encoding="utf-8")
        (folder / "transcript.json").write_text(json.dumps(session.transcript.to_json(), indent=2), encoding="utf-8")
    return folder


def apply_retention(cfg: Config) -> int:
    """Delete call folders older than ``postcall.retention_days``. Returns how many were removed."""
    days = cfg.postcall.retention_days
    root = cfg.path(cfg.postcall.calls_dir)
    if days <= 0 or not root.is_dir():
        return 0
    cutoff = time.time() - days * 86400
    removed = 0
    for day in root.iterdir():
        if not day.is_dir():
            continue
        for call in day.iterdir():
            if call.is_dir() and call.stat().st_mtime < cutoff:
                shutil.rmtree(call, ignore_errors=True)
                removed += 1
        if not any(day.iterdir()):
            day.rmdir()
    return removed


async def send_telegram(cfg: Config, text: str, client: httpx.AsyncClient | None = None) -> None:
    token, chat = cfg.secrets.telegram_bot_token, cfg.postcall.telegram.chat_id
    if not token or not chat:
        raise RuntimeError("Telegram delivery is enabled but TELEGRAM_BOT_TOKEN or postcall.telegram.chat_id is missing")
    own = client is None
    client = client or httpx.AsyncClient(timeout=20)
    try:
        for start in range(0, len(text), _TELEGRAM_LIMIT):
            resp = await client.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": text[start:start + _TELEGRAM_LIMIT]},
            )
            if resp.status_code != 200:
                # The URL holds the token, so report the status only.
                raise RuntimeError(f"Telegram refused the message (HTTP {resp.status_code})")
    finally:
        if own:
            await client.aclose()


def send_email(cfg: Config, subject: str, body: str, attachments: list[Path]) -> None:
    e = cfg.postcall.email
    if not (e.to and e.smtp_host):
        raise RuntimeError("email delivery is enabled but postcall.email.to or smtp_host is missing")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, e.sender or e.smtp_user or e.to, e.to
    msg.set_content(body)
    for path in attachments:
        if path.is_file():
            msg.add_attachment(path.read_bytes(), maintype="text", subtype="plain", filename=path.name)
    with smtplib.SMTP(e.smtp_host, e.smtp_port, timeout=30) as smtp:
        smtp.starttls()
        if e.smtp_user:
            smtp.login(e.smtp_user, cfg.secrets.smtp_password)
        smtp.send_message(msg)


async def finish_call(
    session: CallSession,
    cfg: Config,
    llm: LLMEngine,
    index: Any | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> CallResult:
    """Everything that happens after hang-up. One failing step never stops the others."""
    result = CallResult(session.id, "")
    transcript_md = session.transcript.to_markdown(bot_name(cfg))
    try:
        llm_summary = await summarise(llm, transcript_md, cfg)
    except Exception as exc:
        log.exception("call %s: summary failed", session.id)
        result.errors.append(f"summary: {type(exc).__name__}")
        llm_summary = "The summary could not be generated; see the transcript."
    result.summary = build_summary(session, llm_summary, cfg)

    try:
        result.folder = save_call(session, result.summary, cfg)
        apply_retention(cfg)
    except Exception as exc:
        log.exception("call %s: saving failed", session.id)
        result.errors.append(f"save: {type(exc).__name__}")

    # A test call (benchmark) is saved for inspection but never delivered or remembered.
    test = session.test
    if cfg.postcall.telegram.enabled and not test:
        try:
            await send_telegram(cfg, result.summary, http_client)
            result.delivered.append("telegram")
        except Exception as exc:
            # The request URL contains the bot token; only our own messages are safe to repeat.
            reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            log.error("call %s: Telegram delivery failed: %s", session.id, reason)
            result.errors.append(f"telegram: {reason}")
    if cfg.postcall.email.enabled and not test:
        try:
            attach = [result.folder / "transcript.md"] if result.folder else []
            subject = f"Call summary {datetime.fromtimestamp(session.transcript.started, timezone.utc):%Y-%m-%d %H:%M} UTC"
            await asyncio.to_thread(send_email, cfg, subject, result.summary, attach)
            result.delivered.append("email")
        except Exception as exc:
            log.error("call %s: email delivery failed: %s", session.id, type(exc).__name__)
            result.errors.append(f"email: {type(exc).__name__}")

    if not test and index is not None and cfg.postcall.add_to_memory and cfg.postcall.save_transcript and session.transcript.lines:
        try:
            from .knowledge import document_from_text

            started = datetime.fromtimestamp(session.transcript.started, timezone.utc)
            doc = document_from_text(
                f"calls:{started:%Y-%m-%d}/{started:%H%M%S}_{session.id}", "calls",
                f"Call on {started:%Y-%m-%d %H:%M} UTC", f"{result.summary}\n## Transcript\n{transcript_md}\n",
            )
            await asyncio.to_thread(index.upsert, doc)
        except Exception as exc:
            log.exception("call %s: adding to memory failed", session.id)
            result.errors.append(f"memory: {type(exc).__name__}")
    return result
