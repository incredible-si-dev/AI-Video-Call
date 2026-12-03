"""CLI: ``python -m standin.knowledge sync|stats|search``."""
from __future__ import annotations

import argparse
import json
import sys

from ..config import ConfigError, load_config
from .sync import KnowledgeSync, open_index


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m standin.knowledge")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("sync", "stats", "search"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=None, help="path to bot.yaml")
        if name == "search":
            sp.add_argument("query")
            sp.add_argument("--source", choices=["code", "docs", "chat", "calls"], default=None)
            sp.add_argument("-k", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    args = _parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    index = open_index(cfg)
    try:
        if args.cmd == "sync":
            report = KnowledgeSync(cfg, index).run()
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            return 1 if report.errors else 0
        if args.cmd == "stats":
            print(json.dumps(index.stats(), indent=2))
            return 0
        hits = index.search(
            args.query,
            sources=[args.source] if args.source else None,
            k=args.k or cfg.knowledge.max_hits,
            min_score=cfg.knowledge.min_score,
        )
        if not hits:
            print("no results")
        for h in hits:
            lines = f":{h.start_line}-{h.end_line}" if h.start_line is not None else ""
            flag = " (private)" if h.private else ""
            snippet = " ".join(h.text.split())[:200]
            print(f"{h.score:.2f}  [{h.source}] {h.path}{lines}{flag}\n    {snippet}")
        return 0
    finally:
        index.close()


if __name__ == "__main__":
    raise SystemExit(main())
