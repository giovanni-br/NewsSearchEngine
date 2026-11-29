from datetime import date
from pathlib import Path

import pytest

from newssearch.index.bm25 import BM25Config, BM25Index, CorpusMismatchError, file_sha256
from newssearch.retrieve.base import SearchFilters
from newssearch.retrieve.bm25 import BM25Retriever

DOCS = [
    ("d1", "Heat beat Wizards", "Bam Adebayo scored 83 points for Miami.", date(2026, 3, 2)),
    (
        "d2",
        "Canada Liberals near majority",
        "Another lawmaker defected to Carney.",
        date(2026, 3, 3),
    ),
    (
        "d3",
        "Markets rally",
        "Asian shares advanced as investors watched Iran talks.",
        date(2026, 3, 5),
    ),
    ("d4", "Iran talks stall", "Diplomats said negotiations with Iran paused.", date(2026, 3, 6)),
]


def _index(cfg: BM25Config | None = None) -> BM25Index:
    ids, titles, bodies, days = zip(*DOCS, strict=True)
    return BM25Index.build(ids, titles, bodies, days, cfg)


def test_relevant_doc_ranks_first() -> None:
    hits = BM25Retriever(_index()).retrieve("Adebayo points", k=10)
    assert hits[0].doc_id == "d1"


def test_stemming_matches_inflections() -> None:
    hits = BM25Retriever(_index()).retrieve("defecting lawmakers", k=10)
    assert [h.doc_id for h in hits] == ["d2"]


def test_no_match_returns_empty() -> None:
    assert BM25Retriever(_index()).retrieve("zzzunknownword", k=10) == []
    assert BM25Retriever(_index()).retrieve("the and of", k=10) == []  # stopwords only


def test_only_matching_docs_returned_and_k_respected() -> None:
    r = BM25Retriever(_index())
    assert {h.doc_id for h in r.retrieve("Iran", k=10)} == {"d3", "d4"}
    assert len(r.retrieve("Iran", k=1)) == 1


def test_title_boost_prefers_title_match() -> None:
    # "Iran" is in d4's title and both bodies; boosted title should win.
    hits = BM25Retriever(_index(BM25Config(title_boost=3))).retrieve("Iran", k=2)
    assert hits[0].doc_id == "d4"


def test_date_filter_inclusive() -> None:
    r = BM25Retriever(_index())
    f = SearchFilters(date_from=date(2026, 3, 5), date_to=date(2026, 3, 5))
    assert [h.doc_id for h in r.retrieve("Iran", k=10, filters=f)] == ["d3"]


def test_save_load_roundtrip(tmp_path: Path) -> None:
    idx = _index()
    idx.save(tmp_path / "idx")
    loaded = BM25Index.load(tmp_path / "idx")
    q = "Iran talks"
    assert BM25Retriever(loaded).retrieve(q, 4) == BM25Retriever(idx).retrieve(q, 4)
    assert loaded.cfg == idx.cfg


def test_corpus_checksum_mismatch_rejected(tmp_path: Path) -> None:
    corpus = tmp_path / "articles.parquet"
    corpus.write_bytes(b"corpus v1")
    sha = file_sha256(corpus)
    ids, titles, bodies, days = zip(*DOCS, strict=True)
    BM25Index.build(ids, titles, bodies, days, corpus_sha256=sha).save(tmp_path / "idx")

    assert BM25Index.load(tmp_path / "idx", expected_corpus_sha256=sha).corpus_sha256 == sha
    corpus.write_bytes(b"corpus v2")
    with pytest.raises(CorpusMismatchError):
        BM25Index.load(tmp_path / "idx", expected_corpus_sha256=file_sha256(corpus))
