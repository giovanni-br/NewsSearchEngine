"""Relevance x freshness blend (ADR-024).

final = alpha * relevance + (1 - alpha) * freshness
- relevance: the candidate scores min-max scaled to [0, 1] within the query
- freshness: 0.5 ** (age_days / half_life_days), age = query_day - publish_day
  (>= 0; documents after the query time are filtered out before this step)
Ties keep the incoming order (stable sort).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from newssearch.retrieve.base import Hit


@dataclass(frozen=True, slots=True)
class FreshnessConfig:
    alpha: float = 1.0  # 1.0 = relevance only (blend off)
    half_life_days: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("freshness alpha must be between 0 and 1")
        if self.half_life_days <= 0:
            raise ValueError("freshness half-life must be positive")


def freshness(age_days: float, half_life_days: float) -> float:
    return float(0.5 ** (max(0.0, age_days) / half_life_days))


def blend(
    hits: Sequence[Hit], publish_days: Sequence[int], query_day: int, cfg: FreshnessConfig
) -> list[Hit]:
    if not hits or cfg.alpha >= 1.0:
        return list(hits)
    scores = [h.score for h in hits]
    lo, hi = min(scores), max(scores)
    rel = [(s - lo) / (hi - lo) if hi > lo else 1.0 for s in scores]
    final = [
        cfg.alpha * r + (1 - cfg.alpha) * freshness(query_day - d, cfg.half_life_days)
        for r, d in zip(rel, publish_days, strict=True)
    ]
    order = sorted(range(len(hits)), key=lambda i: -final[i])
    return [Hit(hits[i].doc_id, final[i]) for i in order]
