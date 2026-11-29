"""Retrieval latency benchmark: k x date-filter width.

python -m newssearch.eval.bench_latency [--repeats N]

Queries are a fixed hand-written list (not from the eval set), so the benchmark
never touches dev/test data. Only retrieval is timed (no rerank, no API).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

from newssearch.index.bm25 import BM25Index, file_sha256
from newssearch.retrieve.base import SearchFilters
from newssearch.retrieve.bm25 import BM25Retriever

QUERIES = [
    "iran war oil prices",
    "what did the federal reserve say about interest rates",
    "nba scoring record",
    "canada liberal majority government",
    "earthquake death toll",
    "Trump tariffs China",
    "who won the election",
    "ukraine russia peace talks",
    "stock market today",
    "climate change report",
    "Apple new iPhone launch",
    "ICE immigration detention",
    "World Cup 2026 training camp",
    "measles outbreak cases",
    "AI regulation European Union",
    "bitcoin price",
    "hurricane",
    "supreme court ruling abortion",
    "india pakistan border tensions",
    "oscars best picture",
]
START = date(2026, 3, 2)
WIDTHS: list[int | None] = [None, 1, 3, 5]  # None = no filter; else days from START
KS = [10, 100, 1000]


def _filters(width: int | None) -> SearchFilters | None:
    if width is None:
        return None
    return SearchFilters(date_from=START, date_to=START + timedelta(days=width - 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    corpus = data_dir / "corpus" / "articles.parquet"
    index = BM25Index.load(data_dir / "index" / "bm25", expected_corpus_sha256=file_sha256(corpus))
    r = BM25Retriever(index)
    for q in QUERIES:  # warm-up
        r.retrieve(q, 10)

    rows = []
    for width in WIDTHS:
        for k in KS:
            f = _filters(width)
            ms: list[float] = []
            for _ in range(args.repeats):
                for q in QUERIES:
                    t0 = time.perf_counter()
                    r.retrieve(q, k, f)
                    ms.append((time.perf_counter() - t0) * 1000)
            ms.sort()
            rows.append(
                {
                    "filter_days": width or "none",
                    "k": k,
                    "n": len(ms),
                    "p50_ms": round(statistics.median(ms), 2),
                    "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 2),
                    "mean_ms": round(statistics.fmean(ms), 2),
                }
            )
    print(f"bm25 {asdict(index.cfg)}  docs={len(index)}")
    print(f"{'filter':>7} {'k':>5} {'p50':>8} {'p95':>8} {'mean':>8}  (ms, n={rows[0]['n']})")
    for row in rows:
        print(
            f"{row['filter_days']!s:>7} {row['k']:>5} {row['p50_ms']:>8} "
            f"{row['p95_ms']:>8} {row['mean_ms']:>8}"
        )
    out = data_dir / "bench" / "latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "docs": len(index),
                "bm25": asdict(index.cfg),
                "corpus_sha256": index.corpus_sha256,
                "rows": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
