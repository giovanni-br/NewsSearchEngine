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
    score: float
    snippet: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    retriever: str
    reranker: str
    reranked: bool = Field(
        description="true if the reranker ordered these results; false if BM25 order was "
        "served (reranker off, busy, or not enough time left)"
    )
    took_ms: float
    corpus_sha256: str | None


class Health(BaseModel):
    status: str
    docs: int
    corpus_sha256: str | None
    retriever: str
    reranker: str
    bm25: dict[str, float | int | bool]
