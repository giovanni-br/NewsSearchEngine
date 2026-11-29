"""Ingest: select (remote, cached) -> clean -> exact dedup -> corpus parquet + manifest."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime, time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from newssearch.ingest.clean import junk_reason, template_body_ids
from newssearch.ingest.config import IngestConfig
from newssearch.ingest.dedup import Article, dedup_exact
from newssearch.ingest.source import select_articles


def extract(cfg: IngestConfig, force: bool = False) -> int:
    """Remote selection, cached at ``cfg.selected_path``."""
    if cfg.selected_path.exists() and not force:
        return int(pq.read_metadata(cfg.selected_path).num_rows)
    return select_articles(cfg, cfg.selected_path)


def build(cfg: IngestConfig) -> dict[str, Any]:
    table = pq.read_table(cfg.selected_path)
    rows: list[dict[str, Any]] = table.to_pylist()

    dropped: Counter[str] = Counter()
    clean: list[dict[str, Any]] = []
    for r in rows:
        reason = junk_reason(
            r["title"] or "", r["text"] or "", cfg.min_clean_chars, cfg.boilerplate_max_chars
        )
        if reason:
            dropped[reason] += 1
        else:
            clean.append(r)

    template = template_body_ids(
        ((r["doc_id"], r["hostname"] or "", r["title"] or "", r["text"] or "") for r in clean),
        cfg.template_min_titles,
    )
    dropped["template_body"] = len(template)
    clean = [r for r in clean if r["doc_id"] not in template]

    articles = [
        Article(
            doc_id=r["doc_id"],
            title=r["title"] or "",
            body=r["text"] or "",
            published_at=datetime.combine(r["publish_date"], time(), tzinfo=UTC),
        )
        for r in clean
    ]
    result = dedup_exact(articles, cfg.dedup_min_body_chars)
    kept_ids = {a.doc_id for a in result.kept}
    kept = [r for r in clean if r["doc_id"] in kept_ids]

    cfg.corpus_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.corpus_path.with_suffix(".tmp.parquet")
    pq.write_table(pa.Table.from_pylist(kept, schema=table.schema), tmp, compression="zstd")
    tmp.replace(cfg.corpus_path)

    manifest: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "config": {k: str(v) for k, v in asdict(cfg).items()},
        "counts": {
            "selected": len(rows),
            "dropped_too_short": dropped["too_short"],
            "dropped_boilerplate": dropped["boilerplate"],
            "dropped_template_body": dropped["template_body"],
            "after_clean": len(clean),
            "duplicates_removed": result.n_removed,
            "final": len(kept),
        },
        "final_per_publish_date": dict(
            sorted(Counter(r["publish_date"].isoformat() for r in kept).items())
        ),
    }
    cfg.manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest
