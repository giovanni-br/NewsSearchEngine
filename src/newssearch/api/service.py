"""Search pipeline: retrieve -> rerank -> build response. Framework-free so it can be
used by the API, the eval job and tests alike."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from newssearch.api.schemas import SearchRequest, SearchResponse, SearchResult
from newssearch.api.snippet import make_snippet
from newssearch.index.bm25 import to_day
from newssearch.index.docstore import Doc, DocStore
from newssearch.rerank.base import IdentityReranker, Reranker
from newssearch.rerank.freshness import FreshnessConfig, blend
from newssearch.retrieve.base import Hit, Retriever, SearchFilters
from newssearch.retrieve.temporal import has_temporal_intent

logger = logging.getLogger(__name__)

MIN_RERANK_BUDGET_S = 0.6  # skip reranking when less time than this is left


@dataclass(frozen=True, slots=True)
class ServiceConfig:
    retrieve_depth: int = 100
    rerank_depth: int = 20
    rerank_concurrency: int = 2  # max reranks in flight (ADR-020)
    rerank_queue_wait_s: float = 0.3  # wait this long for a slot, else serve BM25 order
    min_rerank_budget_s: float = MIN_RERANK_BUDGET_S
    freshness: FreshnessConfig = FreshnessConfig()  # alpha = 1.0 means off (ADR-024)

    def __post_init__(self) -> None:
        if self.retrieve_depth < 1 or self.rerank_depth < 1:
            raise ValueError("retrieve_depth and rerank_depth must be >= 1")
        if self.rerank_depth > self.retrieve_depth:
            raise ValueError("rerank_depth cannot exceed retrieve_depth")
        if self.rerank_concurrency < 1:
            raise ValueError("rerank_concurrency must be >= 1 (use reranker=none to disable)")
        if self.rerank_queue_wait_s < 0 or self.min_rerank_budget_s < 0:
            raise ValueError("rerank_queue_wait_s and min_rerank_budget_s must be >= 0")


class SearchService:
    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        store: DocStore,
        cfg: ServiceConfig,
        corpus_sha256: str | None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.store = store
        self.cfg = cfg
        self.corpus_sha256 = corpus_sha256
        self._slots = threading.BoundedSemaphore(cfg.rerank_concurrency)
        self._default_as_of = store.max_publish_date() if len(store) else None

    def _rerank_or_fallback(
        self, query: str, head: list[Hit], docs: list[Doc], deadline: float | None
    ) -> tuple[list[Hit], bool]:
        """Rerank when a slot frees up in time; otherwise keep retriever order (fast,
        never an error). Returns (hits, reranked)."""
        if isinstance(self.reranker, IdentityReranker) or not head:
            return head, False
        wait = self.cfg.rerank_queue_wait_s
        if deadline is not None:
            wait = min(wait, deadline - time.monotonic() - self.cfg.min_rerank_budget_s)
        if wait < 0 or not self._slots.acquire(timeout=wait):
            return head, False
        try:
            if deadline is not None and deadline - time.monotonic() < self.cfg.min_rerank_budget_s:
                return head, False
            try:
                reranked = self.reranker.rerank(query, head, docs)
            except Exception:
                logger.exception("reranker failed; falling back to retriever order")
                return head, False
            return reranked, True
        finally:
            self._slots.release()

    def search(self, req: SearchRequest, deadline: float | None = None) -> SearchResponse:
        """``deadline`` is a time.monotonic() value; reranking is skipped if it would
        not finish in time."""
        t0 = time.perf_counter()
        as_of = req.as_of or self._default_as_of
        date_to = req.date_to
        if as_of is not None and (date_to is None or date_to > as_of):
            date_to = as_of  # never return articles published after the query time
        filters = SearchFilters(date_from=req.date_from, date_to=date_to)
        depth = max(self.cfg.retrieve_depth, req.k)
        hits = self.retriever.retrieve(req.query, depth, filters)
        # Rerank (and blend) a fixed-size head only, whatever k is: cost and behaviour
        # must not depend on k (frozen config: depth 20). Ranks below keep BM25 order.
        head, tail = hits[: self.cfg.rerank_depth], hits[self.cfg.rerank_depth :]
        head_docs = [self.store.get(h.doc_id) for h in head]
        reranked, did_rerank = self._rerank_or_fallback(req.query, head, head_docs, deadline)
        fresh = (
            as_of is not None
            and self.cfg.freshness.alpha < 1.0
            and has_temporal_intent(req.query)
            and bool(reranked)
        )
        if fresh and as_of is not None:  # `as_of` check narrows the type for mypy
            by_head = {d.doc_id: d for d in head_docs}
            reranked = blend(
                reranked,
                [to_day(by_head[h.doc_id].publish_date) for h in reranked],
                to_day(as_of),
                self.cfg.freshness,
            )
        ranked = (reranked + tail)[: req.k]
        by_id = {d.doc_id: d for d in head_docs}
        by_id.update({h.doc_id: self.store.get(h.doc_id) for h in ranked if h.doc_id not in by_id})
        logger.info(
            "search k=%d query_chars=%d results=%d reranked=%s fresh=%s took_ms=%.1f",
            req.k,
            len(req.query),
            len(ranked),
            did_rerank,
            fresh,
            (time.perf_counter() - t0) * 1000,
        )
        results = [
            SearchResult(
                rank=i + 1,
                doc_id=h.doc_id,
                title=by_id[h.doc_id].title,
                url=by_id[h.doc_id].url,
                source=by_id[h.doc_id].sitename or by_id[h.doc_id].hostname,
                published_at=by_id[h.doc_id].publish_date,
                score=h.score,
                snippet=make_snippet(req.query, by_id[h.doc_id].text),
            )
            for i, h in enumerate(ranked)
        ]
        return SearchResponse(
            query=req.query,
            results=results,
            retriever=self.retriever.name,
            reranker=self.reranker.name,
            reranked=did_rerank,
            freshness_applied=fresh,
            as_of=as_of,
            took_ms=round((time.perf_counter() - t0) * 1000, 2),
            corpus_sha256=self.corpus_sha256,
        )
