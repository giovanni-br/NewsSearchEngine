"""Article lookup by doc_id, backed by the corpus parquet (kept as one Arrow table)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

COLUMNS = ["doc_id", "url", "hostname", "sitename", "title", "text", "publish_date"]


@dataclass(frozen=True, slots=True)
class Doc:
    doc_id: str
    url: str
    hostname: str
    sitename: str | None
    title: str
    text: str
    publish_date: date


class DocStore:
    def __init__(self, path: Path) -> None:
        self._table = pq.read_table(path, columns=COLUMNS)
        self._row = {d: i for i, d in enumerate(self._table["doc_id"].to_pylist())}

    def max_publish_date(self) -> date:
        import pyarrow.compute as pc

        return date.fromisoformat(str(pc.max(self._table["publish_date"])))

    def __len__(self) -> int:
        return int(self._table.num_rows)

    def get(self, doc_id: str) -> Doc:
        r = self._table.slice(self._row[doc_id], 1).to_pylist()[0]
        return Doc(
            doc_id=r["doc_id"],
            url=r["url"] or "",
            hostname=r["hostname"] or "",
            sitename=r["sitename"],
            title=r["title"] or "",
            text=r["text"] or "",
            publish_date=r["publish_date"],
        )
