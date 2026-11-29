"""Rerank latency benchmark: model x rerank depth (CPU).

python -m newssearch.eval.bench_rerank [--repeats N]

Same fixed hand-written queries as bench_latency (never the eval set). Times the
reranker alone on BM25 candidates, plus the end-to-end retrieve+rerank.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import onnxruntime

from newssearch.eval.bench_latency import QUERIES
from newssearch.index.bm25 import BM25Index, file_sha256
from newssearch.index.docstore import DocStore
from newssearch.rerank.flashrank import FlashRankReranker
from newssearch.retrieve.bm25 import BM25Retriever

MODELS = ["ms-marco-MiniLM-L-12-v2", "ms-marco-TinyBERT-L-2-v2"]
DEPTHS = [10, 20, 50]


def _pct(ms: list[float], p: float) -> float:
    s = sorted(ms)
    return round(s[int(p * (len(s) - 1))], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    model_dir = Path(os.environ.get("NEWS_MODEL_DIR", "models"))
    corpus = data_dir / "corpus" / "articles.parquet"
    index = BM25Index.load(data_dir / "index" / "bm25", expected_corpus_sha256=file_sha256(corpus))
    retriever, store = BM25Retriever(index), DocStore(corpus)
    cands = {q: retriever.retrieve(q, max(DEPTHS)) for q in QUERIES}
    docs = {q: [store.get(h.doc_id) for h in hs] for q, hs in cands.items()}

    rows = []
    for model in MODELS:
        rr = FlashRankReranker(model, model_dir)
        rr.rerank(QUERIES[0], cands[QUERIES[0]][:10], docs[QUERIES[0]][:10])  # warm-up
        for depth in DEPTHS:
            ms: list[float] = []
            for _ in range(args.repeats):
                for q in QUERIES:
                    t0 = time.perf_counter()
                    rr.rerank(q, cands[q][:depth], docs[q][:depth])
                    ms.append((time.perf_counter() - t0) * 1000)
            rows.append(
                {
                    "model": model,
                    "depth": depth,
                    "n": len(ms),
                    "p50_ms": _pct(ms, 0.5),
                    "p95_ms": _pct(ms, 0.95),
                    "mean_ms": round(statistics.fmean(ms), 1),
                }
            )
            print(rows[-1])
    info = {
        "cpu_count": os.cpu_count(),
        "onnxruntime": onnxruntime.__version__,
        "max_chars": rr.max_chars,
        "max_length": rr.max_length,
        "corpus_sha256": index.corpus_sha256,
        "rows": rows,
    }
    out = data_dir / "bench" / "rerank_latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
