"""BM25 retriever. Date filters are applied as a mask over the full score vector
before top-k, so filtering never shrinks the result list below k."""

from __future__ import annotations

import numpy as np

from newssearch.index.bm25 import BM25Index, to_day
from newssearch.retrieve.base import Hit, SearchFilters


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def retrieve(self, query: str, k: int, filters: SearchFilters | None = None) -> list[Hit]:
        scores = self.index.scores(query)
        if filters is not None:
            days = self.index.publish_days
            if filters.date_from is not None:
                scores = np.where(days >= to_day(filters.date_from), scores, 0.0)
            if filters.date_to is not None:
                scores = np.where(days <= to_day(filters.date_to), scores, 0.0)
        k = min(k, len(scores))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        # Stable order: score desc, then index asc for ties (determinism).
        top = top[np.lexsort((top, -scores[top]))]
        ids = self.index.doc_ids
        return [Hit(ids[i], float(scores[i])) for i in top if scores[i] > 0.0]
