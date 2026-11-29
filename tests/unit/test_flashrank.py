from datetime import date
from typing import Any

import pytest

import newssearch.rerank.flashrank as fr
from newssearch.index.docstore import Doc
from newssearch.retrieve.base import Hit


class FakeRanker:
    def __init__(self, **kw: Any) -> None:
        self.seen: list[str] = []

    def rerank(self, request: Any) -> list[dict[str, Any]]:
        self.seen = [p["text"] for p in request.passages]
        # Score = count of "match" in the passage; ties stay in input order.
        return [{"id": p["id"], "score": p["text"].count("match")} for p in request.passages]


def _doc(i: str, text: str) -> Doc:
    return Doc(i, "u", "h", None, f"T{i}", text, date(2026, 3, 2))


@pytest.fixture
def reranker(monkeypatch: pytest.MonkeyPatch) -> fr.FlashRankReranker:
    monkeypatch.setattr(fr, "Ranker", FakeRanker)
    return fr.FlashRankReranker(max_chars=20)


def test_reorders_by_score_and_keeps_ties_stable(reranker: fr.FlashRankReranker) -> None:
    docs = [_doc("a", "nothing"), _doc("b", "match match"), _doc("c", "x"), _doc("d", "match")]
    hits = [Hit(d.doc_id, 1.0) for d in docs]
    assert [h.doc_id for h in reranker.rerank("q", hits, docs)] == ["b", "d", "a", "c"]


def test_body_truncated_title_included(reranker: fr.FlashRankReranker) -> None:
    reranker.rerank("q", [Hit("a", 1.0)], [_doc("a", "y" * 100)])
    assert reranker._ranker.seen == ["Ta. " + "y" * 20]


def test_empty(reranker: fr.FlashRankReranker) -> None:
    assert reranker.rerank("q", [], []) == []
