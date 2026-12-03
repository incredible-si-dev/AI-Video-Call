"""Entry point: ``python -m standin_client --config config.yaml``."""
from __future__ import annotations

import argparse
import logging
import sys

from .config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="standin_client", description="AI stand-in Windows client")
    parser.add_argument("--config", default="config.yaml", help="path to the YAML config (default: config.yaml)")
    parser.add_argument("--no-ui", action="store_true", help="run without the status window (Ctrl+C to quit)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    from .app import App

    App(config, ui=not args.no_ui).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
