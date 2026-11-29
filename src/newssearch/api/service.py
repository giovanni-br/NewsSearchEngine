"""Search pipeline: retrieve -> rerank -> build response. Framework-free so it can be
used by the API, the eval job and tests alike."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from newssearch.api.schemas import SearchRequest, SearchResponse, SearchResult
from newssearch.api.snippet import make_snippet
from newssearch.index.docstore import Doc, DocStore
from newssearch.rerank.base import IdentityReranker, Reranker
from newssearch.retrieve.base import Hit, Retriever, SearchFilters


@dataclass(frozen=True, slots=True)
class ServiceConfig:
    retrieve_depth: int = 100
    rerank_depth: int = 20
    rerank_concurrency: int = 2  # max reranks in flight (ADR-020)
    rerank_queue_wait_s: float = 0.3  # wait this long for a slot, else serve BM25 order
    min_rerank_budget_s: float = 0.6  # skip reranking when less time than this is left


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
            return self.reranker.rerank(query, head, docs), True
        finally:
            self._slots.release()

    def search(self, req: SearchRequest, deadline: float | None = None) -> SearchResponse:
        """``deadline`` is a time.monotonic() value; reranking is skipped if it would
        not finish in time."""
        t0 = time.perf_counter()
        filters = SearchFilters(date_from=req.date_from, date_to=req.date_to)
        depth = max(self.cfg.retrieve_depth, req.k)
        hits = self.retriever.retrieve(req.query, depth, filters)
        head = hits[: max(self.cfg.rerank_depth, req.k)]
        docs = [self.store.get(h.doc_id) for h in head]
        reranked, did_rerank = self._rerank_or_fallback(req.query, head, docs, deadline)
        by_id = {d.doc_id: d for d in docs}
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
            for i, h in enumerate(reranked[: req.k])
        ]
        return SearchResponse(
            query=req.query,
            results=results,
            retriever=self.retriever.name,
            reranker=self.reranker.name,
            reranked=did_rerank,
            took_ms=round((time.perf_counter() - t0) * 1000, 2),
            corpus_sha256=self.corpus_sha256,
        )
