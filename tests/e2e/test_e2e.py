"""End-to-end: fixture source -> ingest (select, clean, dedup) -> BM25 index -> API."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from newssearch.api.app import ApiSettings, create_app
from newssearch.index.__main__ import build_index
from newssearch.index.bm25 import BM25Config
from newssearch.ingest.config import IngestConfig
from newssearch.ingest.pipeline import build, extract
from tests.fixtures.make_mini_source import expected, write


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("e2e")
    write(d / "source" / "part-0.parquet")
    cfg = IngestConfig(source_glob=str(d / "source" / "*.parquet"), data_dir=d)
    extract(cfg)
    manifest = build(cfg)
    assert manifest["counts"]["dropped_boilerplate"] == 1
    assert manifest["counts"]["dropped_too_short"] == 1
    assert manifest["counts"]["duplicates_removed"] == 1
    build_index(d, BM25Config())
    return d


@pytest.fixture(scope="module")
def client(data_dir: Path) -> Iterator[TestClient]:
    with TestClient(create_app(ApiSettings(data_dir=data_dir))) as c:
        yield c


def test_ingest_keeps_exactly_expected_docs(data_dir: Path) -> None:
    ids = set(pq.read_table(data_dir / "corpus" / "articles.parquet")["doc_id"].to_pylist())
    assert ids == expected("kept")


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["docs"] == len(expected("kept"))
    assert body["bm25"]["k1"] == 1.5 and body["bm25"]["b"] == 0.75
    assert body["version"] and "git_sha" in body


def test_search_returns_relevant_article_with_snippet(client: TestClient) -> None:
    r = client.post("/v1/search", json={"query": "Adebayo 83 points", "k": 3})
    assert r.status_code == 200
    res = r.json()["results"]
    assert res[0]["doc_id"] == "nba_ap"  # earliest copy is the representative
    assert "Adebayo" in res[0]["snippet"]
    assert [x["rank"] for x in res] == list(range(1, len(res) + 1))


def test_date_filter(client: TestClient) -> None:
    r = client.post(
        "/v1/search",
        json={
            "query": "Iran oil earthquake Japan",
            "date_from": "2026-03-06",
            "date_to": "2026-03-06",
        },
    )
    assert [x["doc_id"] for x in r.json()["results"]] == ["quake"]


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/v1/search", json={"query": ""}).status_code == 422
    assert client.post("/v1/search", json={"query": "x", "k": 0}).status_code == 422
    bad_dates = {"query": "x", "date_from": "2026-03-06", "date_to": "2026-03-02"}
    assert client.post("/v1/search", json=bad_dates).status_code == 422
    assert client.post("/v1/search", json={"query": "x", "extra": 1}).status_code == 422


def test_index_corpus_mismatch_refuses_to_start(data_dir: Path, tmp_path: Path) -> None:
    import shutil

    d = tmp_path / "copy"
    shutil.copytree(data_dir, d)
    corpus = d / "corpus" / "articles.parquet"
    t = pq.read_table(corpus)
    pq.write_table(t.slice(0, t.num_rows - 1), corpus)  # corpus changed, index not rebuilt
    with (
        pytest.raises(RuntimeError, match="built from corpus"),
        TestClient(create_app(ApiSettings(data_dir=d))),
    ):
        pass


MODEL_DIR = Path("/app/models")


@pytest.mark.skipif(
    not (MODEL_DIR / "ms-marco-MiniLM-L-12-v2").exists(),
    reason="FlashRank model is baked only into the Docker image",
)
def test_search_with_baked_flashrank_model(data_dir: Path) -> None:
    settings = ApiSettings(data_dir=data_dir, reranker="flashrank", model_dir=MODEL_DIR)
    with TestClient(create_app(settings)) as c:
        r = c.post("/v1/search", json={"query": "Adebayo 83 points", "k": 3})
        assert r.status_code == 200
        body = r.json()
        assert body["reranker"] == "flashrank:ms-marco-MiniLM-L-12-v2"
        assert body["results"][0]["doc_id"] == "nba_ap"


def test_api_freshness_with_as_of(data_dir: Path) -> None:
    """API integration: temporal query + as_of -> blend on, no article after as_of;
    the same query without temporal intent -> blend off."""
    with TestClient(create_app(ApiSettings(data_dir=data_dir, freshness_alpha=0.8))) as c:
        body = {"query": "latest Iran oil markets earthquake Japan", "as_of": "2026-03-05"}
        r = c.post("/v1/search", json=body).json()
        assert r["freshness_applied"] is True and r["as_of"] == "2026-03-05"
        assert r["results"] and all(x["published_at"] <= "2026-03-05" for x in r["results"])
        assert "quake" not in {x["doc_id"] for x in r["results"]}  # published 2026-03-06
        plain = c.post("/v1/search", json={**body, "query": "Iran oil markets"}).json()
        assert plain["freshness_applied"] is False
        bad = c.post("/v1/search", json={"query": "x", "as_of": "not-a-date"})
        assert bad.status_code == 422


def test_api_freshness_off_by_default(client: TestClient) -> None:
    r = client.post("/v1/search", json={"query": "latest Iran oil markets"}).json()
    assert r["freshness_applied"] is False and r["as_of"] == "2026-03-06"


def test_timeout_returns_504(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time as _time

    from newssearch.api.service import SearchService

    def slow(self: SearchService, req: object, deadline: float | None = None) -> None:
        _time.sleep(0.5)

    with TestClient(create_app(ApiSettings(data_dir=data_dir, timeout_s=0.05))) as c:
        monkeypatch.setattr(SearchService, "search", slow)
        assert c.post("/v1/search", json={"query": "x"}).status_code == 504


def test_unknown_reranker_fails_at_startup(data_dir: Path) -> None:
    with (
        pytest.raises(ValueError, match="unknown reranker"),
        TestClient(create_app(ApiSettings(data_dir=data_dir, reranker="nope"))),
    ):
        pass
