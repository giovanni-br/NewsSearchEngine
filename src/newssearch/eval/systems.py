"""Run systems over an eval split and build the judging pool.

python -m newssearch.eval.systems --split dev

Systems (ADR-002/003/013):
- bm25:            BM25 top-100.
- bm25+flashrank:  BM25 top-100, top ``rerank_depth`` reranked by FlashRank, ranks
                   beyond that keep BM25 order (so Recall@100 is shared).
Writes runs/<split>_<system>.json (ranked doc_ids + per-query latency + config) and
pool_<split>.json = union of each system's top-``pool_depth`` + the source article.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from newssearch.api.app import ApiSettings
from newssearch.index.bm25 import BM25Index, file_sha256
from newssearch.index.docstore import DocStore
from newssearch.rerank.base import Reranker
from newssearch.retrieve.bm25 import BM25Retriever

RETRIEVE_DEPTH = 100
POOL_DEPTH = 10


def load_queries(data_dir: Path, split: str) -> list[dict[str, Any]]:
    path = data_dir / "eval" / f"queries_{split}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def build_pool(
    runs: Mapping[str, Mapping[str, Sequence[str]]],
    sources: Mapping[str, str],
    depth: int = POOL_DEPTH,
) -> dict[str, list[str]]:
    """qid -> sorted unique doc_ids: every system's top-``depth`` plus the source."""
    pool: dict[str, set[str]] = {q: {src} for q, src in sources.items()}
    for run in runs.values():
        for q, ranking in run.items():
            pool[q].update(ranking[:depth])
    return {q: sorted(docs) for q, docs in sorted(pool.items())}


def run_system(
    name: str,
    queries: list[dict[str, Any]],
    retriever: BM25Retriever,
    store: DocStore,
    reranker: Reranker | None,
    rerank_depth: int,
) -> dict[str, Any]:
    rankings: dict[str, list[str]] = {}
    latency_ms: dict[str, float] = {}
    for q in queries:
        t0 = time.perf_counter()
        hits = retriever.retrieve(q["query"], RETRIEVE_DEPTH)
        if reranker is not None:
            head = hits[:rerank_depth]
            docs = [store.get(h.doc_id) for h in head]
            hits = reranker.rerank(q["query"], head, docs) + hits[rerank_depth:]
        latency_ms[q["qid"]] = (time.perf_counter() - t0) * 1000
        rankings[q["qid"]] = [h.doc_id for h in hits]
    return {"system": name, "rankings": rankings, "latency_ms": latency_ms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--split", default="dev", choices=["dev", "dev_hard", "test", "test_hard"]
    )  # test is scored only once, later
    args = ap.parse_args()
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    settings = ApiSettings.from_env()
    corpus = data_dir / "corpus" / "articles.parquet"
    sha = file_sha256(corpus)
    if args.split.startswith("test"):
        # Test is scored once, only with the frozen config (ADR-021).
        if os.environ.get("NEWS_FROZEN") != "1":
            raise SystemExit("test splits need the frozen config: --env-file config/frozen.env")
        if os.environ.get("NEWS_FROZEN_CORPUS_SHA256") != sha:
            raise SystemExit("corpus differs from the one frozen in config/frozen.env")
    index = BM25Index.load(data_dir / "index" / "bm25", expected_corpus_sha256=sha)
    if args.split.startswith("test"):
        from newssearch.index.__main__ import bm25_config_from_env

        if bm25_config_from_env() != index.cfg:
            raise SystemExit(f"index BM25 config {index.cfg} != frozen {bm25_config_from_env()}")
    retriever, store = BM25Retriever(index), DocStore(corpus)
    queries = load_queries(data_dir, args.split)

    from newssearch.rerank.flashrank import FlashRankReranker

    flash = FlashRankReranker(settings.rerank_model, settings.model_dir, settings.rerank_max_length)
    flash.rerank("warm up", [], [])
    config = {
        "corpus_sha256": sha,
        "bm25": asdict(index.cfg),
        "retrieve_depth": RETRIEVE_DEPTH,
        "rerank_depth": settings.rerank_depth,
        "rerank_model": settings.rerank_model,
        "rerank_max_length": settings.rerank_max_length,
        "rerank_max_chars": flash.max_chars,
    }
    runs = {
        "bm25": run_system("bm25", queries, retriever, store, None, settings.rerank_depth),
        "bm25+flashrank": run_system(
            "bm25+flashrank", queries, retriever, store, flash, settings.rerank_depth
        ),
    }
    out = data_dir / "eval" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        run["config"] = config
        (out / f"{args.split}_{name}.json").write_text(json.dumps(run, indent=1))
    pool = build_pool(
        {n: r["rankings"] for n, r in runs.items()}, {q["qid"]: q["source_doc_id"] for q in queries}
    )
    (data_dir / "eval" / f"pool_{args.split}.json").write_text(json.dumps(pool, indent=1))
    sizes = [len(v) for v in pool.values()]
    print(
        f"pool: {len(pool)} queries, {sum(sizes)} docs, "
        f"mean {sum(sizes) / len(sizes):.1f}/query, min {min(sizes)}, max {max(sizes)}"
    )


if __name__ == "__main__":
    main()
