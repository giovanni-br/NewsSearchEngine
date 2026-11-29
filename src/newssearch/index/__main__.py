"""python -m newssearch.index — build the BM25 index from the corpus parquet."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path

import pyarrow.parquet as pq

from newssearch.index.bm25 import BM25Config, BM25Index, file_sha256


def bm25_config_from_env() -> BM25Config:
    return BM25Config(
        k1=float(os.environ.get("NEWS_BM25_K1", "1.5")),
        b=float(os.environ.get("NEWS_BM25_B", "0.75")),
        title_boost=int(os.environ.get("NEWS_BM25_TITLE_BOOST", "2")),
        stem=os.environ.get("NEWS_BM25_STEM", "1") == "1",
    )


def build_index(data_dir: Path, cfg: BM25Config) -> dict[str, object]:
    corpus = data_dir / "corpus" / "articles.parquet"
    out = data_dir / "index" / "bm25"
    t = pq.read_table(corpus, columns=["doc_id", "title", "text", "publish_date"])
    titles = [x or "" for x in t["title"].to_pylist()]
    bodies = [x or "" for x in t["text"].to_pylist()]
    t0 = time.perf_counter()
    sha = file_sha256(corpus)
    idx = BM25Index.build(
        t["doc_id"].to_pylist(), titles, bodies, t["publish_date"].to_pylist(), cfg, sha
    )
    idx.save(out)
    stats = {
        "docs": len(idx),
        "vocab": len(idx.vocab),
        "build_s": round(time.perf_counter() - t0, 1),
        "corpus_sha256": sha,
        "bm25": asdict(cfg),
    }
    (out / "stats.json").write_text(json.dumps(stats))
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    logging.info("index stats %s", build_index(data_dir, bm25_config_from_env()))


if __name__ == "__main__":
    main()
