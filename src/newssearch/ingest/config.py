"""Ingest settings. Defaults are the decided values (ADR-006/007); every field can be
overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DATASET_REVISION = "7f8fe13b0833c005365b81f1dee7c20b7087769b"
DEFAULT_SOURCE_GLOB = (
    f"hf://datasets/ruggsea/infini-news-corpus@{DATASET_REVISION}"
    "/data/year=2026/month=03/*.parquet"
)


@dataclass(frozen=True, slots=True)
class IngestConfig:
    source_glob: str = DEFAULT_SOURCE_GLOB
    language: str = "eng"
    publish_from: date = date(2026, 3, 2)
    publish_to: date = date(2026, 3, 6)
    max_crawl_lag_days: int = 3
    min_clean_chars: int = 300
    boilerplate_max_chars: int = 1000
    dedup_min_body_chars: int = 500
    template_min_titles: int = 3
    data_dir: Path = Path("data")

    @property
    def selected_path(self) -> Path:
        return self.data_dir / "raw" / "selected.parquet"

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "corpus" / "articles.parquet"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "corpus" / "manifest.json"

    @classmethod
    def from_env(cls) -> IngestConfig:
        d = cls()
        env = os.environ.get
        return cls(
            source_glob=env("NEWS_SOURCE_GLOB", d.source_glob),
            language=env("NEWS_LANGUAGE", d.language),
            publish_from=date.fromisoformat(env("NEWS_PUBLISH_FROM", d.publish_from.isoformat())),
            publish_to=date.fromisoformat(env("NEWS_PUBLISH_TO", d.publish_to.isoformat())),
            max_crawl_lag_days=int(env("NEWS_MAX_CRAWL_LAG_DAYS", str(d.max_crawl_lag_days))),
            min_clean_chars=int(env("NEWS_MIN_CLEAN_CHARS", str(d.min_clean_chars))),
            boilerplate_max_chars=int(
                env("NEWS_BOILERPLATE_MAX_CHARS", str(d.boilerplate_max_chars))
            ),
            dedup_min_body_chars=int(env("NEWS_DEDUP_MIN_BODY_CHARS", str(d.dedup_min_body_chars))),
            template_min_titles=int(env("NEWS_TEMPLATE_MIN_TITLES", str(d.template_min_titles))),
            data_dir=Path(env("NEWS_DATA_DIR", str(d.data_dir))),
        )
