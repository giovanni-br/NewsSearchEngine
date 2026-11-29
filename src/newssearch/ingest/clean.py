"""Spam / non-article filters (ADR-007, ADR-010)."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from newssearch.ingest.dedup import normalize

JunkReason = Literal["too_short", "boilerplate"]

# Bot walls, consent / paywall interstitials and error pages. Applied only to short
# bodies: in long bodies these phrases are usually real content.
BOILERPLATE = re.compile(
    r"not a robot|verify (?:that )?you are (?:a )?human|checking your browser|browser check"
    r"|enable javascript|javascript is (?:disabled|required)|captcha|access denied"
    r"|(?:subscribe|sign in|log in) to (?:continue|read)|page not found|403 forbidden"
    r"|ad ?blocker",
)


def junk_reason(
    title: str, body: str, min_chars: int, boilerplate_max_chars: int
) -> JunkReason | None:
    norm = normalize(body)  # normalize() casefolds, so the pattern is lowercase
    if len(norm) < min_chars:
        return "too_short"
    if len(norm) < boilerplate_max_chars and BOILERPLATE.search(normalize(title) + " " + norm):
        return "boilerplate"
    return None


def template_body_ids(rows: Iterable[tuple[str, str, str, str]], min_titles: int = 3) -> set[str]:
    """Failed extractions: the same body on one host under >= ``min_titles`` distinct
    titles is site chrome (menu, disclaimer), not article text. Rows are
    (doc_id, hostname, title, body); returns the doc_ids to drop."""
    groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for doc_id, host, title, body in rows:
        key = hashlib.sha256(normalize(body).encode("utf-8")).hexdigest()
        groups[(host, key)].append((doc_id, normalize(title)))
    drop: set[str] = set()
    for members in groups.values():
        if len({t for _, t in members}) >= min_titles:
            drop.update(d for d, _ in members)
    return drop
