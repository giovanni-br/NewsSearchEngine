"""Temporal-intent router (ADR-024): decides, from the query text alone, whether the
freshness blend applies. Pure function; no model, no corpus statistics.

"new" and "just" are deliberately excluded: on the 140 existing (non-temporal) eval
queries "new" fired 7 times, all false positives ("New York", "a new penal code").
"""

from __future__ import annotations

import re

TEMPORAL_TERMS = (
    "latest",
    "recent",
    "recently",
    "newest",
    "today",
    "tonight",
    "yesterday",
    "this week",
    "this morning",
    "this weekend",
    "breaking",
    "update",
    "updates",
    "current",
    "currently",
    "now",
    "right now",
    "ongoing",
    "so far",
)
_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(TEMPORAL_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def temporal_terms(query: str) -> list[str]:
    return [m.group(1).lower() for m in _PATTERN.finditer(query)]


def has_temporal_intent(query: str) -> bool:
    return bool(_PATTERN.search(query))
