"""Score runs against qrels with predeclared metrics (ADR-008).

python -m newssearch.eval.score --split dev [--baseline bm25]

Per system: nDCG@10 (primary), MRR@10, Recall@100, judged@10 with 95% bootstrap CIs,
plus retrieval+rerank latency p50/p95. Every non-baseline system gets a paired
bootstrap of per-query nDCG@10 differences vs the baseline. Also a per-query-type
nDCG@10 breakdown (descriptive only: ~12 queries per type).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from newssearch.eval.metrics import bootstrap_ci, paired_bootstrap, per_query
from newssearch.eval.systems import load_queries

SPLITS = ["dev", "dev_hard", "test", "test_hard"]
SYSTEMS = ["bm25", "bm25+flashrank"]  # explicit: "dev_*" would also match "dev_hard_*"
METRICS = [("ndcg", 10), ("mrr", 10), ("recall", 100), ("judged", 10)]


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[int(p * (len(s) - 1))]


def score(
    runs: dict[str, dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    query_types: dict[str, str],
    baseline: str,
) -> dict[str, Any]:
    report: dict[str, Any] = {"n_queries": len(qrels), "systems": {}, "vs_baseline": {}}
    per_q_ndcg: dict[str, dict[str, float]] = {}
    for name, run in runs.items():
        sys_report: dict[str, Any] = {}
        for metric, k in METRICS:
            pq = per_query(run["rankings"], qrels, metric, k)
            if metric == "ndcg":
                per_q_ndcg[name] = pq
            e = bootstrap_ci(list(pq.values()))
            sys_report[f"{metric}@{k}"] = {"mean": e.mean, "lo": e.lo, "hi": e.hi}
        lat = list(run["latency_ms"].values())
        sys_report["latency_ms"] = {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95)}
        by_type: dict[str, list[float]] = defaultdict(list)
        for q, v in per_q_ndcg[name].items():
            by_type[query_types[q]].append(v)
        sys_report["ndcg@10_by_type"] = {
            t: {"mean": statistics.fmean(v), "n": len(v)} for t, v in sorted(by_type.items())
        }
        report["systems"][name] = sys_report
    for name in runs:
        if name == baseline:
            continue
        d = paired_bootstrap(per_q_ndcg[baseline], per_q_ndcg[name])
        wins = sum(per_q_ndcg[name][q] > per_q_ndcg[baseline][q] for q in qrels)
        losses = sum(per_q_ndcg[name][q] < per_q_ndcg[baseline][q] for q in qrels)
        report["vs_baseline"][name] = {
            "metric": "ndcg@10",
            "baseline": baseline,
            "diff_mean": d.mean,
            "lo": d.lo,
            "hi": d.hi,
            "significant": d.lo > 0 or d.hi < 0,
            "wins": wins,
            "losses": losses,
            "ties": len(qrels) - wins - losses,
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", help="a split, or several joined by '+'")
    ap.add_argument("--baseline", default="bm25")
    args = ap.parse_args()
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    ev = data_dir / "eval"
    parts = args.split.split("+")
    if any(p not in SPLITS for p in parts):
        raise SystemExit(f"unknown split in {args.split!r}; choose from {SPLITS}")
    qrels: dict[str, dict[str, int]] = {}
    runs: dict[str, dict[str, Any]] = {}
    types: dict[str, str] = {}
    for part in parts:
        qrels.update(json.loads((ev / f"qrels_{part}.json").read_text()))
        types.update({q["qid"]: q["query_type"] for q in load_queries(data_dir, part)})
        for name in SYSTEMS:
            path = ev / "runs" / f"{part}_{name}.json"
            if not path.exists():
                continue
            run = json.loads(path.read_text())
            merged = runs.setdefault(
                name, {"rankings": {}, "latency_ms": {}, "config": run["config"]}
            )
            merged["rankings"].update(run["rankings"])
            merged["latency_ms"].update(run["latency_ms"])
    report = score(runs, qrels, types, args.baseline)
    report["config"] = next(iter(runs.values()))["config"]
    (ev / f"report_{args.split}.json").write_text(json.dumps(report, indent=2))

    print(f"split={args.split} n={report['n_queries']}")
    for name, s in report["systems"].items():
        cells = "  ".join(
            f"{m}={v['mean']:.3f} [{v['lo']:.3f},{v['hi']:.3f}]"
            for m, v in s.items()
            if "@" in m and "by_type" not in m
        )
        lat = s["latency_ms"]
        print(f"{name:>16}  {cells}  p50={lat['p50']:.1f}ms p95={lat['p95']:.1f}ms")
        print(
            f"{'':>16}  by type: "
            + ", ".join(f"{t}={v['mean']:.3f}" for t, v in s["ndcg@10_by_type"].items())
        )
    for name, d in report["vs_baseline"].items():
        print(
            f"{name} - {d['baseline']} nDCG@10: {d['diff_mean']:+.3f} "
            f"[{d['lo']:+.3f},{d['hi']:+.3f}]"
            f" significant={d['significant']} W/L/T={d['wins']}/{d['losses']}/{d['ties']}"
        )


if __name__ == "__main__":
    main()
