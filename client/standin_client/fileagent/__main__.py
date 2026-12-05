"""Run the file agent alone: ``python -m standin_client.fileagent --config <path>``."""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from ..config import ConfigError, load_config
from ..settings import ENV_AGENT_TOKEN, read_env
from .server import FileAgent, FileAgentError


async def _serve(agent: FileAgent) -> None:
    await agent.start()
    print(f"file agent listening on {agent.host}:{agent.port}", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        await agent.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="standin_client.fileagent")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--env", default=None, help="path to the .env file (default: client/.env)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config)
        agent = FileAgent(cfg.file_agent, read_env(args.env).get(ENV_AGENT_TOKEN) or None)
    except (ConfigError, FileAgentError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        asyncio.run(_serve(agent))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
