"""Tiny Infini-News-shaped source fixture (same columns the selection reads).

Each row exercises one ingest rule; ``expected`` says what ingest must do with it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

WIRE = (
    "MIAMI — Bam Adebayo scored 83 points, the second-best scoring effort in NBA history, "
    "to carry the Miami Heat to a 150-129 win over the Washington Wizards on Tuesday night. "
    "Adebayo also set franchise free-throw records and finished with 14 rebounds. "
) * 3
CANADA = (
    "TORONTO — Another opposition lawmaker in Canada has defected to Prime Minister Mark "
    "Carney's governing Liberals, all but assuring he will soon command a majority. "
) * 3
IRAN = (
    "Asian shares advanced on Wednesday as investors awaited signals on when the war with "
    "Iran may end. Oil prices slipped and the dollar was steady against the yen. "
) * 3
QUAKE = (
    "A magnitude 6.1 earthquake struck off the coast of northern Japan on Thursday, "
    "officials said, with no immediate reports of damage or a tsunami warning. "
) * 3


def _r(
    doc_id: str,
    title: str,
    text: str,
    publish: str,
    crawl: datetime,
    lang: str = "eng",
    host: str = "news.test",
) -> dict[str, object]:
    return {
        "warc_record_id": doc_id,
        "url": f"https://{host}/{doc_id}",
        "url_hostname": host,
        "sitename": host,
        "title": title,
        "description": None,
        "text": text,
        "publish_date": publish,
        "warc_date": crawl,
        "language_iso639_3": lang,
    }


def _t(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 3, day, hour, tzinfo=UTC)


# doc_id -> expected outcome
ROWS: list[tuple[dict[str, object], str]] = [
    (_r("nba_ap", "Adebayo scores 83 points", WIRE, "2026-03-02", _t(2), host="ap.test"), "kept"),
    (
        _r("nba_syndicated", "Heat star's historic night", WIRE, "2026-03-03", _t(3)),
        "duplicate",
    ),  # same body, different title
    (_r("canada", "Liberals near majority", CANADA, "2026-03-03", _t(4)), "kept"),
    (_r("markets", "Asian shares advance", IRAN, "2026-03-05", _t(5)), "kept"),
    (_r("quake", "Earthquake off Japan", QUAKE, "2026-03-06", _t(9, 10)), "kept"),  # lag 3
    (
        _r(
            "bot_wall",
            "Browser check...",
            "Confirm that you are not a robot. " * 12,
            "2026-03-04",
            _t(4),
        ),
        "boilerplate",
    ),
    (_r("stub", "Short", "Read more on our app.", "2026-03-04", _t(4)), "too_short"),
    (_r("stale", "Old page recrawled", QUAKE + " old", "2024-02-08", _t(4)), "out_of_window"),
    (_r("late_crawl", "Late", CANADA + " late", "2026-03-02", _t(6)), "out_of_window"),  # lag 4
    (_r("undated", "No date", IRAN + " undated", "", _t(3)), "out_of_window"),
    (_r("spanish", "Noticias", IRAN + " es", "2026-03-03", _t(3), lang="spa"), "out_of_window"),
]


def write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([r for r, _ in ROWS]), path)
    return path


def expected(outcome: str) -> set[str]:
    return {str(r["warc_record_id"]) for r, o in ROWS if o == outcome}
