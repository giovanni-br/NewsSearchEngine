"""Regression tests for the code-review fixes (ADR-026)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from pydantic import BaseModel

from newssearch.api.app import ApiSettings, service_config
from newssearch.api.schemas import SearchRequest
from newssearch.api.service import SearchService, ServiceConfig
from newssearch.eval.llm import LLMClient
from newssearch.eval.llm_cache import BudgetExceededError, CostGuard, LLMCache, Price
from newssearch.index.docstore import Doc
from newssearch.retrieve.base import Hit, SearchFilters

N = 60
DOCS = {
    f"d{i:02d}": Doc(f"d{i:02d}", "u", "h", None, f"t{i}", "x.", date(2026, 3, 2)) for i in range(N)
}


class Retriever:
    name = "fake"

    def retrieve(self, query: str, k: int, filters: SearchFilters | None = None) -> list[Hit]:
        return [Hit(d, float(N - i)) for i, d in enumerate(sorted(DOCS))][:k]


class Store:
    def get(self, doc_id: str) -> Doc:
        return DOCS[doc_id]

    def __len__(self) -> int:
        return N

    def max_publish_date(self) -> date:
        return date(2026, 3, 2)


class ReverseReranker:
    name = "reverse"

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def rerank(self, query: str, hits: Sequence[Hit], docs: Sequence[Doc]) -> list[Hit]:
        self.sizes.append(len(hits))
        return list(reversed(hits))


def test_rerank_depth_is_fixed_whatever_k() -> None:
    rr = ReverseReranker()
    cfg = ServiceConfig(retrieve_depth=50, rerank_depth=20)
    svc = SearchService(Retriever(), rr, Store(), cfg, None)  # type: ignore[arg-type]
    resp = svc.search(SearchRequest(query="q", k=50))
    ids = [r.doc_id for r in resp.results]
    assert rr.sizes == [20]  # reranked exactly the head, not k=50 documents
    assert len(ids) == 50
    assert ids[:20] == [f"d{i:02d}" for i in reversed(range(20))]  # reranked head
    assert ids[20:] == [f"d{i:02d}" for i in range(20, 50)]  # BM25 order below the head


@pytest.mark.parametrize(
    "kw",
    [
        {"retrieve_depth": 0},
        {"rerank_depth": 0},
        {"retrieve_depth": 10, "rerank_depth": 20},
        {"rerank_concurrency": 0},
        {"rerank_queue_wait_s": -1},
    ],
)
def test_invalid_service_config_rejected(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ServiceConfig(**kw)  # type: ignore[arg-type]


def test_timeout_shorter_than_rerank_budget_rejected() -> None:
    with pytest.raises(ValueError, match="never run"):
        service_config(ApiSettings(reranker="flashrank", timeout_s=0.5))
    service_config(ApiSettings(reranker="none", timeout_s=0.5))  # fine without a reranker


class Out(BaseModel):
    answer: str


def test_budget_is_shared_across_clients_on_one_ledger(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite"
    first = LLMCache(db)
    first.put({"k": 1}, {"answer": "x"}, 1, 1, cost_usd=0.9)  # another process spent $0.90
    llm = LLMClient(LLMCache(db), CostGuard(1.0, {"m": Price(1.0, 1.0)}), client=object())  # type: ignore[arg-type]
    with pytest.raises(BudgetExceededError):  # worst case 200k tokens -> $0.2 > remaining $0.1
        llm.structured(
            model="m", prompt_version="v", system="s", user="u" * 600_000, schema=Out, max_tokens=10
        )
