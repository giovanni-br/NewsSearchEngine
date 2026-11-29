"""Reranker admission control (ADR-020): at most N reranks in flight; when busy or
short on time, serve retriever order with reranked=False instead of an error."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from datetime import date

from newssearch.api.schemas import SearchRequest
from newssearch.api.service import SearchService, ServiceConfig
from newssearch.index.docstore import Doc
from newssearch.rerank.base import IdentityReranker
from newssearch.retrieve.base import Hit, SearchFilters

DOCS = {i: Doc(i, f"u/{i}", "h", None, f"title {i}", "body text.", date(2026, 3, 2)) for i in "abc"}


class FakeRetriever:
    name = "fake"

    def retrieve(self, query: str, k: int, filters: SearchFilters | None = None) -> list[Hit]:
        return [Hit("a", 3.0), Hit("b", 2.0), Hit("c", 1.0)][:k]


class FakeStore:
    def get(self, doc_id: str) -> Doc:
        return DOCS[doc_id]

    def max_publish_date(self) -> date:
        return max(d.publish_date for d in DOCS.values())

    def __len__(self) -> int:
        return len(DOCS)


class BlockingReverseReranker:
    """Reverses the order; blocks until ``release`` is set (to hold a slot)."""

    name = "fake-rerank"

    def __init__(self) -> None:
        self.release = threading.Event()
        self.started = threading.Semaphore(0)

    def rerank(self, query: str, hits: Sequence[Hit], docs: Sequence[Doc]) -> list[Hit]:
        self.started.release()
        self.release.wait(5)
        return list(reversed(hits))


class RaisingReranker:
    name = "broken-rerank"

    def rerank(self, query: str, hits: Sequence[Hit], docs: Sequence[Doc]) -> list[Hit]:
        raise RuntimeError("model unavailable")


def _svc(reranker: object, **cfg: float) -> SearchService:
    return SearchService(
        FakeRetriever(),
        reranker,  # type: ignore[arg-type]
        FakeStore(),  # type: ignore[arg-type]
        ServiceConfig(retrieve_depth=3, rerank_depth=3, **cfg),  # type: ignore[arg-type]
        corpus_sha256=None,
    )


REQ = SearchRequest(query="q", k=3)


def _ids(resp: object) -> list[str]:
    return [r.doc_id for r in resp.results]  # type: ignore[attr-defined]


def test_reranks_when_a_slot_is_free() -> None:
    rr = BlockingReverseReranker()
    rr.release.set()
    resp = _svc(rr).search(REQ)
    assert resp.reranked and _ids(resp) == ["c", "b", "a"]


def test_busy_slots_fall_back_to_retriever_order_fast() -> None:
    rr = BlockingReverseReranker()
    svc = _svc(rr, rerank_concurrency=2, rerank_queue_wait_s=0.05)
    holders = [threading.Thread(target=svc.search, args=(REQ,)) for _ in range(2)]
    for t in holders:
        t.start()
    for _ in holders:
        assert rr.started.acquire(timeout=2)  # both slots taken
    t0 = time.monotonic()
    resp = svc.search(REQ)
    assert not resp.reranked and _ids(resp) == ["a", "b", "c"]
    assert time.monotonic() - t0 < 0.5  # waited ~queue_wait, not the full rerank
    rr.release.set()
    for t in holders:
        t.join(2)
    assert svc.search(REQ).reranked  # slots are released afterwards


def test_skips_rerank_when_deadline_is_too_close() -> None:
    rr = BlockingReverseReranker()
    rr.release.set()
    svc = _svc(rr, min_rerank_budget_s=0.6)
    resp = svc.search(REQ, deadline=time.monotonic() + 0.1)
    assert not resp.reranked and _ids(resp) == ["a", "b", "c"]


def test_identity_reranker_reports_not_reranked() -> None:
    assert not _svc(IdentityReranker()).search(REQ).reranked


def test_reranker_exception_falls_back_to_retriever_order() -> None:
    resp = _svc(RaisingReranker()).search(REQ)
    assert not resp.reranked
    assert _ids(resp) == ["a", "b", "c"]
