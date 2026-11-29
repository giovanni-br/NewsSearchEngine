"""Exact-duplicate removal for ingest (ADR-001).

Two articles are exact duplicates when their dedup keys hash to the same SHA-256
digest. The key is the normalized body alone when the body is substantial
(>= ``min_body_chars`` after normalization), because syndicated wire stories are
often republished under a different headline. Short bodies (teasers, stubs) are
too generic to identify a story, so for those the key is title + body.

One representative per hash is kept: the earliest ``published_at``, ties broken
by ``doc_id`` so the result is deterministic.
Near-duplicates are deliberately out of scope.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Article:
    doc_id: str
    title: str
    body: str
    published_at: datetime | None


@dataclass(frozen=True, slots=True)
class DedupResult:
    kept: list[Article]
    # duplicate doc_id -> representative doc_id
    duplicate_of: dict[str, str]

    @property
    def n_removed(self) -> int:
        return len(self.duplicate_of)


def normalize(text: str) -> str:
    """NFKC, casefold, collapse all whitespace runs to one space, strip."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return _WHITESPACE.sub(" ", text).strip()


DEFAULT_MIN_BODY_CHARS = 500


def content_hash(article: Article, min_body_chars: int = DEFAULT_MIN_BODY_CHARS) -> str:
    body = normalize(article.body)
    if len(body) >= min_body_chars:
        payload = "b\x1f" + body
    else:
        # Unit separator keeps "a" + "b c" distinct from "a b" + "c"; the prefix keeps
        # the two key kinds in separate hash spaces.
        payload = "tb\x1f" + normalize(article.title) + "\x1f" + body
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _rank_key(article: Article) -> tuple[bool, datetime, str]:
    # Undated articles sort after dated ones.
    missing = article.published_at is None
    return (missing, article.published_at or datetime.max, article.doc_id)


def dedup_exact(
    articles: Iterable[Article], min_body_chars: int = DEFAULT_MIN_BODY_CHARS
) -> DedupResult:
    """Keep one representative per content hash, preserving input order of representatives."""
    groups: dict[str, list[Article]] = {}
    order: list[str] = []
    for article in articles:
        h = content_hash(article, min_body_chars)
        if h not in groups:
            groups[h] = []
            order.append(h)
        groups[h].append(article)

    kept: list[Article] = []
    duplicate_of: dict[str, str] = {}
    for h in order:
        members = groups[h]
        rep = min(members, key=_rank_key)
        kept.append(rep)
        for m in members:
            if m is not rep:
                duplicate_of[m.doc_id] = rep.doc_id
    return DedupResult(kept=kept, duplicate_of=duplicate_of)
