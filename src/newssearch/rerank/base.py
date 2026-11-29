"""Shared reranker interface; swappable by config like retrievers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from newssearch.index.docstore import Doc
from newssearch.retrieve.base import Hit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: Sequence[Hit], docs: Sequence[Doc]) -> list[Hit]: ...


class IdentityReranker:
    """No-op: keeps retriever order. Baseline and fallback."""

    name = "none"

    def rerank(self, query: str, hits: Sequence[Hit], docs: Sequence[Doc]) -> list[Hit]:
        return list(hits)
