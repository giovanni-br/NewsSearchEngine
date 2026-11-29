"""Shared retriever interface: every retriever (BM25 now, dense / RRF later) is
swappable by config as long as it implements ``Retriever``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SearchFilters:
    date_from: date | None = None  # inclusive, on publish_date
    date_to: date | None = None  # inclusive


@dataclass(frozen=True, slots=True)
class Hit:
    doc_id: str
    score: float


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int, filters: SearchFilters | None = None) -> list[Hit]: ...
