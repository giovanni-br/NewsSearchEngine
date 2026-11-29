"""Typed request/response schemas for /v1/search and /health."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=512)
    k: int = Field(default=10, ge=1, le=50)
    date_from: date | None = Field(default=None, description="inclusive, on publish date")
    date_to: date | None = Field(default=None, description="inclusive, on publish date")
    as_of: date | None = Field(
        default=None,
        description="query time (end of this day). Articles published later are excluded and "
        "freshness is measured from it. Default: the newest publish date in the index.",
    )

    @model_validator(mode="after")
    def _check(self) -> SearchRequest:
        if not self.query.strip():
            raise ValueError("query must not be blank")
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be <= date_to")
        return self


class SearchResult(BaseModel):
    rank: int
    doc_id: str
    title: str
    url: str
    source: str
    published_at: date
    score: float = Field(
        description="ranking score; only meaningful for ordering within this response "
        "(reranker, BM25 or blended scale depending on reranked / freshness_applied)"
    )
    snippet: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    retriever: str
    reranker: str
    freshness_applied: bool = Field(
        default=False, description="true if the query had temporal intent and the blend ran"
    )
    as_of: date | None = None
    reranked: bool = Field(
        description="true if the reranker ordered these results; false if BM25 order was "
        "served (reranker off, busy, or not enough time left)"
    )
    took_ms: float
    corpus_sha256: str | None


class Health(BaseModel):
    status: str
    version: str
    git_sha: str
    docs: int
    corpus_sha256: str | None
    retriever: str
    reranker: str
    bm25: dict[str, float | int | bool]
