"""Temporal slice evaluation (ADR-024).

python -m newssearch.eval.temporal_eval run   --split dev_temporal
python -m newssearch.eval.temporal_eval judge --split dev_temporal
python -m newssearch.eval.temporal_eval score --split dev_temporal

run   : for every query, retrieval is cut at its ``as_of`` (no future articles).
        Systems: bm25, bm25+flashrank, and the freshness blend over FlashRank's top
        RERANK_DEPTH for every (alpha, half-life) in GRID. A blend only reorders that
        head, so pool = BM25 top 10 U FlashRank top 20 U source covers every config.
judge : time-aware rubric (judge-temporal-v1). The judge sees the query time and each
        article's publish date; grade 2 needs relevance AND the latest state as of then.
score : nDCG@10 (time-aware qrels), plus judge-free freshness: mean age of the top 10
        (days before as_of) and Fresh@10 (share published on the as_of day), with
        bootstrap CIs and paired nDCG@10 differences vs bm25+flashrank.
Test temporal splits require the frozen config, which must include the chosen blend.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import time
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from newssearch.eval.judge import ARTICLE_CHARS, GROUP_SIZE, JudgeError, groups, shuffled
from newssearch.eval.llm import LLMClient
from newssearch.eval.metrics import bootstrap_ci, paired_bootstrap, per_query
from newssearch.eval.pricing import JUDGE_MODEL
from newssearch.eval.systems import load_queries
from newssearch.index.bm25 import BM25Index, file_sha256, to_day
from newssearch.index.docstore import DocStore
from newssearch.rerank.freshness import FreshnessConfig, blend
from newssearch.retrieve.base import SearchFilters
from newssearch.retrieve.bm25 import BM25Retriever

RETRIEVE_DEPTH = 100
RERANK_DEPTH = 20
GRID = [(a, h) for a in (0.8, 0.6, 0.4) for h in (1.0, 2.0)]
BASELINE = "bm25+flashrank"
PROMPT_VERSION = "judge-temporal-v1"


def blend_name(alpha: float, half_life: float) -> str:
    return f"fresh_a{alpha:g}_h{half_life:g}"


def _ev(data_dir: Path) -> Path:
    return data_dir / "eval"


# ---------------------------------------------------------------- run
def temporal_pool(
    bm25: dict[str, list[str]],
    reranked: dict[str, list[str]],
    sources: dict[str, str],
    bm25_depth: int = 10,
    head_depth: int = RERANK_DEPTH,
) -> dict[str, list[str]]:
    """BM25 top-10 U reranked head U source. A blend only reorders the reranked head, so
    every blend config's top-10 lies inside this pool (tested)."""
    return {
        q: sorted({src} | set(bm25[q][:bm25_depth]) | set(reranked[q][:head_depth]))
        for q, src in sources.items()
    }


def run(data_dir: Path, split: str) -> None:
    from newssearch.api.app import ApiSettings
    from newssearch.rerank.flashrank import FlashRankReranker

    settings = ApiSettings.from_env()
    corpus = data_dir / "corpus" / "articles.parquet"
    sha = file_sha256(corpus)
    if split.startswith("test") and (
        os.environ.get("NEWS_FROZEN") != "1" or os.environ.get("NEWS_FROZEN_CORPUS_SHA256") != sha
    ):
        raise SystemExit("test splits need the frozen config: --env-file config/frozen.env")
    index = BM25Index.load(data_dir / "index" / "bm25", expected_corpus_sha256=sha)
    retriever, store = BM25Retriever(index), DocStore(corpus)
    flash = FlashRankReranker(settings.rerank_model, settings.model_dir, settings.rerank_max_length)
    grid = GRID
    if split.startswith("test"):  # only the frozen blend is scored on test
        grid = [(settings.freshness_alpha, settings.freshness_half_life_days)]

    rankings: dict[str, dict[str, list[str]]] = {BASELINE: {}, "bm25": {}}
    for a, h in grid:
        rankings[blend_name(a, h)] = {}
    latency: dict[str, list[float]] = {k: [] for k in rankings}
    for q in load_queries(data_dir, split):
        as_of = date.fromisoformat(q["as_of"])
        f = SearchFilters(date_to=as_of)
        t0 = time.perf_counter()
        hits = retriever.retrieve(q["query"], RETRIEVE_DEPTH, f)
        t_bm25 = (time.perf_counter() - t0) * 1000
        head = hits[:RERANK_DEPTH]
        docs = [store.get(x.doc_id) for x in head]
        t1 = time.perf_counter()
        reranked = flash.rerank(q["query"], head, docs)
        t_rr = (time.perf_counter() - t1) * 1000
        tail = [x.doc_id for x in hits[RERANK_DEPTH:]]
        rankings["bm25"][q["qid"]] = [x.doc_id for x in hits]
        rankings[BASELINE][q["qid"]] = [x.doc_id for x in reranked] + tail
        latency["bm25"].append(t_bm25)
        latency[BASELINE].append(t_bm25 + t_rr)
        days = {d.doc_id: to_day(d.publish_date) for d in docs}
        for a, h in grid:
            t2 = time.perf_counter()
            b = blend(
                reranked, [days[x.doc_id] for x in reranked], to_day(as_of), FreshnessConfig(a, h)
            )
            latency[blend_name(a, h)].append(t_bm25 + t_rr + (time.perf_counter() - t2) * 1000)
            rankings[blend_name(a, h)][q["qid"]] = [x.doc_id for x in b] + tail

    out = _ev(data_dir) / "runs"
    out.mkdir(parents=True, exist_ok=True)
    for name, r in rankings.items():
        lat = dict(zip(r, latency[name], strict=True))
        (out / f"{split}_{name}.json").write_text(
            json.dumps(
                {"system": name, "rankings": r, "latency_ms": lat, "corpus_sha256": sha}, indent=1
            )
        )
    pool = temporal_pool(
        rankings["bm25"],
        rankings[BASELINE],
        {q["qid"]: q["source_doc_id"] for q in load_queries(data_dir, split)},
    )
    (_ev(data_dir) / f"pool_{split}.json").write_text(json.dumps(pool, indent=1))
    sizes = [len(v) for v in pool.values()]
    print(
        f"systems={list(rankings)} pool docs={sum(sizes)} mean/query={statistics.fmean(sizes):.1f}"
    )


# ---------------------------------------------------------------- judge
SYSTEM = (
    "You are an expert relevance assessor for a news search engine. The searcher wants the "
    "most recent news. You receive the query, the time it was asked (end of the given day), "
    "and several news articles with their publish dates (all on or before the query time). "
    "Grade EACH article independently on this absolute scale; do not compare articles with "
    "each other and do not try to spread the grades:\n"
    "2 = relevant to the query AND reflects the latest state of the story as of the query "
    "time (typically published on that day or the day before, or clearly reporting the most "
    "recent development).\n"
    "1 = relevant to the query's topic but outdated or superseded by later developments, or "
    "only partially relevant.\n"
    "0 = not relevant: a different story or topic, or it only shares a few words with the "
    "query.\n"
    "Judge only from the text and dates shown. Return one grade per article id, with a "
    "reason of at most 15 words."
)


class Grade(BaseModel):
    article_id: int
    grade: Literal[0, 1, 2]
    reason: str = Field(description="at most 15 words")


class Judgments(BaseModel):
    grades: list[Grade]


def _render(query: str, as_of: str, docs: list[tuple[str, str, str]]) -> str:
    parts = [f"<query>{query}</query>\n<query_time>end of {as_of}</query_time>"]
    for i, (title, published, text) in enumerate(docs, start=1):
        parts.append(
            f'<article id="{i}">\n<published>{published}</published>\n<title>{title}</title>\n'
            f"<text>{' '.join(text.split())[:ARTICLE_CHARS]}</text>\n</article>"
        )
    return "\n\n".join(parts)


def judge(data_dir: Path, split: str) -> None:
    store = DocStore(data_dir / "corpus" / "articles.parquet")
    pool: dict[str, list[str]] = json.loads((_ev(data_dir) / f"pool_{split}.json").read_text())
    queries = {q["qid"]: q for q in load_queries(data_dir, split)}
    llm = LLMClient.from_env(data_dir)
    qrels: dict[str, dict[str, int]] = {}
    log = []
    for qid in sorted(pool):
        q = queries[qid]
        qrels[qid] = {}
        for group in groups(shuffled(qid, pool[qid]), GROUP_SIZE):
            docs = [store.get(d) for d in group]
            for d in docs:
                if d.publish_date > date.fromisoformat(q["as_of"]):
                    raise ValueError(f"{qid}: pool contains {d.doc_id} published after as_of")
            j = llm.structured(
                model=JUDGE_MODEL,
                prompt_version=PROMPT_VERSION,
                system=SYSTEM,
                user=_render(
                    q["query"],
                    q["as_of"],
                    [(d.title, d.publish_date.isoformat(), d.text) for d in docs],
                ),
                schema=Judgments,
                max_tokens=60 * len(group) + 200,
            )
            by_id = {g.article_id: g for g in j.grades}
            if sorted(by_id) != list(range(1, len(group) + 1)) or len(j.grades) != len(group):
                raise JudgeError(f"{qid}: bad ids {[g.article_id for g in j.grades]}")
            for i, doc_id in enumerate(group, start=1):
                qrels[qid][doc_id] = by_id[i].grade
                log.append(
                    {
                        "qid": qid,
                        "doc_id": doc_id,
                        "grade": by_id[i].grade,
                        "reason": by_id[i].reason,
                    }
                )
        logging.info("%s judged %d (spent $%.3f)", qid, len(pool[qid]), llm.guard.spent_usd)
    (_ev(data_dir) / f"qrels_{split}.json").write_text(json.dumps(qrels, indent=1))
    (_ev(data_dir) / f"judgments_{split}.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in log)
    )
    g = [v for q in qrels.values() for v in q.values()]
    logging.info(
        "qrels %d: 2/1/0 = %d/%d/%d; spent_total=$%.3f",
        len(g),
        g.count(2),
        g.count(1),
        g.count(0),
        llm.guard.spent_usd,
    )


# ---------------------------------------------------------------- score
def score(data_dir: Path, split: str) -> dict[str, Any]:
    ev = _ev(data_dir)
    qrels = json.loads((ev / f"qrels_{split}.json").read_text())
    queries = {q["qid"]: q for q in load_queries(data_dir, split)}
    store = DocStore(data_dir / "corpus" / "articles.parquet")
    runs = {
        p.stem.removeprefix(f"{split}_"): json.loads(p.read_text())
        for p in sorted((ev / "runs").glob(f"{split}_*.json"))
    }
    report: dict[str, Any] = {
        "split": split,
        "n_queries": len(qrels),
        "systems": {},
        "vs_baseline": {},
    }
    ndcg: dict[str, dict[str, float]] = {}
    for name, run in runs.items():
        r = run["rankings"]
        ndcg[name] = per_query(r, qrels, "ndcg", 10)
        judged = per_query(r, qrels, "judged", 10)
        ages, fresh = [], []
        for qid in sorted(qrels):
            as_of = to_day(date.fromisoformat(queries[qid]["as_of"]))
            top = [as_of - to_day(store.get(d).publish_date) for d in r[qid][:10]]
            ages.append(statistics.fmean(top) if top else 0.0)
            fresh.append(sum(a == 0 for a in top) / 10)
        lat = sorted(run["latency_ms"].values())
        report["systems"][name] = {
            "ndcg@10": vars_ci(list(ndcg[name].values())),
            "mean_age_days@10": vars_ci(ages),
            "fresh@10": vars_ci(fresh),
            # 1.0 is expected for pooled systems (pool built from their tops): a sanity
            # check, not evidence of completeness.
            "judged@10": statistics.fmean(judged.values()),
            "latency_p50_ms": statistics.median(lat),
            "latency_p95_ms": lat[int(0.95 * (len(lat) - 1))],
        }
    for name in runs:
        if name != BASELINE:
            d = paired_bootstrap(ndcg[BASELINE], ndcg[name])
            report["vs_baseline"][name] = {
                "diff": d.mean,
                "lo": d.lo,
                "hi": d.hi,
                "significant": d.lo > 0 or d.hi < 0,
            }
    (ev / f"report_{split}.json").write_text(json.dumps(report, indent=2))
    return report


def vars_ci(values: list[float]) -> dict[str, float]:
    e = bootstrap_ci(values)
    return {"mean": e.mean, "lo": e.lo, "hi": e.hi}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "judge", "score"])
    ap.add_argument("--split", required=True, choices=["dev_temporal", "test_temporal"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    if args.step == "run":
        run(data_dir, args.split)
    elif args.step == "judge":
        judge(data_dir, args.split)
    else:
        r = score(data_dir, args.split)
        print(f"{args.split} n={r['n_queries']}")
        for name, s in r["systems"].items():
            n, a, f = s["ndcg@10"], s["mean_age_days@10"], s["fresh@10"]
            cmp = r["vs_baseline"].get(name)
            extra = (
                f"  vs {BASELINE}: {cmp['diff']:+.3f} [{cmp['lo']:+.3f},{cmp['hi']:+.3f}]"
                if cmp
                else ""
            )
            print(
                f"{name:>18} nDCG@10={n['mean']:.3f} [{n['lo']:.3f},{n['hi']:.3f}]  "
                f"age@10={a['mean']:.2f}d  fresh@10={f['mean']:.2f}  "
                f"judged@10={s['judged@10']:.2f}  p50={s['latency_p50_ms']:.0f}ms{extra}"
            )


if __name__ == "__main__":
    main()
