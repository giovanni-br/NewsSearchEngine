"""python -m newssearch.ingest [extract|build|all] [--force]"""

from __future__ import annotations

import argparse
import json
import logging

from newssearch.ingest.config import IngestConfig
from newssearch.ingest.pipeline import build, extract


def main() -> None:
    p = argparse.ArgumentParser(prog="newssearch.ingest")
    p.add_argument("step", choices=["extract", "build", "all"], default="all", nargs="?")
    p.add_argument("--force", action="store_true", help="re-run the remote selection")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = IngestConfig.from_env()
    if args.step in ("extract", "all"):
        logging.info("selected %d rows -> %s", extract(cfg, args.force), cfg.selected_path)
    if args.step in ("build", "all"):
        logging.info("manifest:\n%s", json.dumps(build(cfg)["counts"], indent=2))


if __name__ == "__main__":
    main()
