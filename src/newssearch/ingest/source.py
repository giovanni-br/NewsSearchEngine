"""Select the corpus from the Infini-News parquet glob with DuckDB (ADR-006)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import duckdb

from newssearch.ingest.config import IngestConfig

# The constant warc_date bounds let DuckDB skip row groups (shards are sorted by crawl
# time); the per-row window then ties each article's crawl date to its own publish date.
_SELECT_SQL = """
SELECT
    warc_record_id AS doc_id,
    url,
    url_hostname AS hostname,
    sitename,
    title,
    description,
    text,
    pd AS publish_date,
    warc_date
FROM (
    SELECT *, TRY_CAST(NULLIF(publish_date, '') AS DATE) AS pd
    FROM read_parquet($glob)
)
WHERE warc_date >= CAST($crawl_from AS TIMESTAMPTZ)
  AND warc_date < CAST($crawl_to AS TIMESTAMPTZ)
  AND language_iso639_3 = $language
  AND pd BETWEEN CAST($publish_from AS DATE) AND CAST($publish_to AS DATE)
  AND CAST(warc_date AS DATE) BETWEEN pd AND pd + CAST($lag AS INTEGER)
"""


def connect(glob: str) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")  # CAST(warc_date AS DATE) is the UTC date
    if glob.startswith(("hf://", "http://", "https://")):
        con.execute("INSTALL httpfs; LOAD httpfs;")
    return con


def select_articles(cfg: IngestConfig, out: Path) -> int:
    """Write the selected rows to ``out`` (zstd parquet) and return the row count."""
    out.parent.mkdir(parents=True, exist_ok=True)
    crawl_to = cfg.publish_to + timedelta(days=cfg.max_crawl_lag_days + 1)
    params = {
        "glob": cfg.source_glob,
        "crawl_from": f"{cfg.publish_from.isoformat()} 00:00:00+00",
        "crawl_to": f"{crawl_to.isoformat()} 00:00:00+00",
        "language": cfg.language,
        "publish_from": cfg.publish_from.isoformat(),
        "publish_to": cfg.publish_to.isoformat(),
        "lag": cfg.max_crawl_lag_days,
    }
    con = connect(cfg.source_glob)
    tmp = out.with_suffix(".tmp.parquet")
    con.sql(_SELECT_SQL, params=params).write_parquet(str(tmp), compression="zstd")
    tmp.replace(out)  # atomic: a crashed run never leaves a half-written file
    row = con.execute("SELECT count(*) FROM read_parquet(?)", [str(out)]).fetchone()
    if row is None:
        raise RuntimeError(f"could not count rows in {out}")
    return int(row[0])
