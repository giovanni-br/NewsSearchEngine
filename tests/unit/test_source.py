"""The selection SQL on a tiny local parquet fixture (no network)."""

from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from newssearch.ingest.config import IngestConfig
from newssearch.ingest.source import select_articles


def _row(doc_id: str, publish: str, crawl: datetime, lang: str = "eng") -> dict[str, object]:
    return {
        "warc_record_id": doc_id,
        "url": f"https://x.test/{doc_id}",
        "url_hostname": "x.test",
        "sitename": "X",
        "title": doc_id,
        "description": None,
        "text": "body",
        "publish_date": publish,
        "warc_date": crawl,
        "language_iso639_3": lang,
    }


def test_date_window_and_language(tmp_path: Path) -> None:
    rows = [
        _row("in_same_day", "2026-03-02", datetime(2026, 3, 2, 23, tzinfo=UTC)),
        _row("in_lag3", "2026-03-06", datetime(2026, 3, 9, 12, tzinfo=UTC)),
        _row("lag4", "2026-03-05", datetime(2026, 3, 9, 1, tzinfo=UTC)),
        _row("crawl_before_pub", "2026-03-04", datetime(2026, 3, 3, 22, tzinfo=UTC)),
        _row("pub_out_of_range", "2026-03-01", datetime(2026, 3, 2, 1, tzinfo=UTC)),
        _row("empty_pub", "", datetime(2026, 3, 3, tzinfo=UTC)),
        _row("bad_pub", "not-a-date", datetime(2026, 3, 3, tzinfo=UTC)),
        _row("spanish", "2026-03-03", datetime(2026, 3, 3, tzinfo=UTC), lang="spa"),
    ]
    src = tmp_path / "part-0.parquet"
    pq.write_table(pa.Table.from_pylist(rows), src)
    cfg = IngestConfig(source_glob=str(tmp_path / "*.parquet"), data_dir=tmp_path)

    n = select_articles(cfg, cfg.selected_path)

    got = pq.read_table(cfg.selected_path).to_pylist()
    assert n == 2
    assert {r["doc_id"] for r in got} == {"in_same_day", "in_lag3"}
    assert {r["publish_date"] for r in got} == {date(2026, 3, 2), date(2026, 3, 6)}
