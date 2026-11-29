"""as_of clamp (no future articles) and router-gated freshness blend in the service."""

from __future__ import annotations

from datetime import date

from newssearch.api.schemas import SearchRequest
from newssearch.api.service import SearchService, ServiceConfig
from newssearch.index.docstore import Doc
from newssearch.rerank.base import IdentityReranker
from newssearch.rerank.freshness import FreshnessConfig
from newssearch.retrieve.base import Hit, SearchFilters

# "old" is the most relevant but 3 days older than "fresh"; "future" is after as_of.
DOCS = {
    "old": Doc("old", "u", "h", None, "t old", "x.", date(2026, 3, 2)),
    "fresh": Doc("fresh", "u", "h", None, "t fresh", "x.", date(2026, 3, 5)),
    "future": Doc("future", "u", "h", None, "t future", "x.", date(2026, 3, 6)),
}
SCORES = {"old": 10.0, "fresh": 8.0, "future": 9.0}


class Retriever:
    name = "fake"

    def retrieve(self, query: str, k: int, filters: SearchFilters | None = None) -> list[Hit]:
        out = [
            Hit(d, s)
            for d, s in sorted(SCORES.items(), key=lambda x: -x[1])
            if filters is None or filters.date_to is None or DOCS[d].publish_date <= filters.date_to
        ]
        return out[:k]


class Store:
    def get(self, doc_id: str) -> Doc:
        return DOCS[doc_id]

    def __len__(self) -> int:
        return len(DOCS)

    def max_publish_date(self) -> date:
        return date(2026, 3, 6)


def _svc(alpha: float) -> SearchService:
    cfg = ServiceConfig(retrieve_depth=3, rerank_depth=3, freshness=FreshnessConfig(alpha, 1.0))
    return SearchService(Retriever(), IdentityReranker(), Store(), cfg, None)  # type: ignore[arg-type]


def _ids(resp: object) -> list[str]:
    return [r.doc_id for r in resp.results]  # type: ignore[attr-defined]


def test_as_of_excludes_future_articles() -> None:
    r = _svc(1.0).search(SearchRequest(query="oil prices", as_of=date(2026, 3, 5)))
    assert "future" not in _ids(r) and r.as_of == date(2026, 3, 5)


def test_blend_applies_only_with_temporal_intent() -> None:
    # min-max relevance: old = 1, fresh = 0; freshness (as_of Mar 5): old 0.125, fresh 1.
    # alpha 0.4 -> old 0.475, fresh 0.6.
    svc = _svc(0.4)
    plain = svc.search(SearchRequest(query="oil prices", as_of=date(2026, 3, 5)))
    assert _ids(plain) == ["old", "fresh"] and not plain.freshness_applied
    temporal = svc.search(SearchRequest(query="latest oil prices", as_of=date(2026, 3, 5)))
    assert _ids(temporal) == ["fresh", "old"] and temporal.freshness_applied


def test_alpha_one_disables_blend() -> None:
    r = _svc(1.0).search(SearchRequest(query="latest oil prices", as_of=date(2026, 3, 5)))
    assert _ids(r) == ["old", "fresh"] and not r.freshness_applied


def test_default_as_of_is_newest_indexed_day() -> None:
    assert _svc(1.0).search(SearchRequest(query="oil")).as_of == date(2026, 3, 6)
