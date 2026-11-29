"""Query-biased snippet: the sentence window with the most query-term overlap."""

from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\w\w+")


def _terms(text: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(text)}


def make_snippet(query: str, text: str, max_chars: int = 300) -> str:
    text = " ".join(text.split())
    if not text:
        return ""
    sentences = _SENT.split(text)
    q = _terms(query)
    # Ties keep the earliest sentence (news leads are informative).
    best = max(range(len(sentences)), key=lambda i: (len(q & _terms(sentences[i])), -i))
    snippet = sentences[best]
    # Extend with following sentences while it fits.
    j = best + 1
    while j < len(sentences) and len(snippet) + 1 + len(sentences[j]) <= max_chars:
        snippet += " " + sentences[j]
        j += 1
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return snippet
