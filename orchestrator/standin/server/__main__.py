"""Run the orchestrator: ``python -m standin.server --config ../config/bot.yaml``."""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
from datetime import datetime, timezone

from aiohttp import web

from ..config import Config, load_config
from .app import Orchestrator, create_app


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "t": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": "orchestrator",
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(cfg: Config, level: str = "INFO") -> None:
    log_dir = cfg.path(cfg.server.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        logging.handlers.RotatingFileHandler(
            log_dir / "orchestrator.log", maxBytes=10_000_000, backupCount=5, encoding="utf-8"
        ),
    ]
    for h in handlers:
        h.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=handlers, force=True)
    # httpx logs full request URLs at INFO, and the Telegram URL contains the bot token.
    for noisy in ("httpx", "httpcore", "aioice", "aiortc"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def check_bind(cfg, host: str) -> None:
    """Without an API token the server is a local development server only."""
    if not cfg.secrets.api_token and host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"refusing to listen on {host} without STANDIN_API_TOKEN in .env "
                         "(deploy/setup.sh generates one); only 127.0.0.1 may run without it")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI stand-in orchestrator")
    parser.add_argument("--config", help="path to bot.yaml (built-in defaults if omitted)")
    parser.add_argument("--host", help="override server.host")
    parser.add_argument("--port", type=int, help="override server.port")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, args.log_level)
    host = args.host or cfg.server.host
    check_bind(cfg, host)
    app = create_app(Orchestrator(cfg))
    web.run_app(app, host=host, port=args.port or cfg.server.port, access_log=None)


if __name__ == "__main__":
    main()
