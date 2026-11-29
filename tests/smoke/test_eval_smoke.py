"""Deterministic eval smoke test (CI): fixture corpus + hand-written qrels.

Catches functional regressions in retrieve -> rank -> metrics. It asserts quality
floors, not exact rankings; ranking-quality comparisons use the frozen dev set.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from newssearch.api.app import ApiSettings, build_service
from newssearch.api.schemas import SearchRequest
from newssearch.eval.metrics import bootstrap_ci, per_query
from newssearch.index.__main__ import build_index
from newssearch.index.bm25 import BM25Config
from newssearch.ingest.config import IngestConfig
from newssearch.ingest.pipeline import build, extract
from tests.fixtures.make_mini_source import write

QUERIES = {
    "s1": "Heat center historic 83 point game",
    "s2": "Canadian opposition MP joins Carney's party",
    "s3": "Asian stock markets Iran war oil",
    "s4": "Japan offshore quake tsunami",
}
QRELS = {
    "s1": {"nba_ap": 2},
    "s2": {"canada": 2},
    "s3": {"markets": 2},
    "s4": {"quake": 2},
}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("smoke")
    write(d / "source" / "part-0.parquet")
    cfg = IngestConfig(source_glob=str(d / "source" / "*.parquet"), data_dir=d)
    extract(cfg)
    build(cfg)
    build_index(d, BM25Config())
    return d


def test_bm25_quality_floor(data_dir: Path) -> None:
    svc = build_service(ApiSettings(data_dir=data_dir))
    run = {
        q: [r.doc_id for r in svc.search(SearchRequest(query=text, k=10)).results]
        for q, text in QUERIES.items()
    }
    ndcg = per_query(run, QRELS, "ndcg", 10)
    assert bootstrap_ci(list(ndcg.values()), n_resamples=500).mean >= 0.9, ndcg
    assert all(r for r in run.values())  # every query returns results
