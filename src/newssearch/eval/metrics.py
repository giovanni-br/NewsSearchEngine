"""Ranking metrics over graded qrels (2/1/0) with bootstrap CIs. Pure functions.

Predeclared conventions:
- nDCG@k uses linear gain (rel) and log2(rank + 1) discount, like trec_eval. The
  ideal ranking comes from all judged docs for the query.
- Unjudged docs count as non-relevant (gain 0); judged@k is reported alongside
  so pool bias is visible.
- Recall@k and MRR@k treat rel >= 1 as relevant.
- 95% CIs: percentile bootstrap over queries (10,000 resamples, fixed seed).
  System comparisons use a paired bootstrap on per-query differences.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

Qrels = Mapping[str, Mapping[str, int]]  # query_id -> doc_id -> grade
Run = Mapping[str, Sequence[str]]  # query_id -> ranked doc_ids


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    ideal = dcg(sorted(judgments.values(), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([judgments.get(d, 0) for d in ranking[:k]]) / ideal


def recall_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    relevant = {d for d, g in judgments.items() if g >= 1}
    if not relevant:
        return 0.0
    return len(relevant & set(ranking[:k])) / len(relevant)


def mrr_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    for i, d in enumerate(ranking[:k]):
        if judgments.get(d, 0) >= 1:
            return 1.0 / (i + 1)
    return 0.0


def judged_at_k(ranking: Sequence[str], judgments: Mapping[str, int], k: int) -> float:
    top = ranking[:k]
    return sum(d in judgments for d in top) / k if k > 0 else 0.0


METRICS = {"ndcg": ndcg_at_k, "recall": recall_at_k, "mrr": mrr_at_k, "judged": judged_at_k}


def per_query(run: Run, qrels: Qrels, metric: str, k: int) -> dict[str, float]:
    """Scores for every query in qrels; a query missing from the run scores 0."""
    fn = METRICS[metric]
    return {q: fn(run.get(q, []), qrels[q], k) for q in sorted(qrels)}


@dataclass(frozen=True, slots=True)
class Estimate:
    mean: float
    lo: float
    hi: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.lo:.3f}, {self.hi:.3f}] (n={self.n})"


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> Estimate:
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int(alpha / 2 * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return Estimate(sum(values) / n, lo, hi, n)


def paired_bootstrap(
    a: Mapping[str, float], b: Mapping[str, float], n_resamples: int = 10_000, seed: int = 0
) -> Estimate:
    """CI of mean(b - a) over shared queries. Excludes 0 -> significant difference."""
    if set(a) != set(b):
        raise ValueError("systems must be scored on the same queries")
    diffs = [b[q] - a[q] for q in sorted(a)]
    return bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
