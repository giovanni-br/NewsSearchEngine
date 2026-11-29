import csv
import json
from pathlib import Path

import pytest

from newssearch.eval import review
from newssearch.ingest.config import IngestConfig
from newssearch.ingest.pipeline import build, extract
from tests.fixtures.make_mini_source import write


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    write(tmp_path / "source" / "part-0.parquet")
    cfg = IngestConfig(source_glob=str(tmp_path / "source" / "*.parquet"), data_dir=tmp_path)
    extract(cfg)
    build(cfg)
    monkeypatch.setattr(review, "SPLITS", ["dev"])
    ev = tmp_path / "eval"
    ev.mkdir()
    rows = [
        {"qid": "dev-000", "query": "old a", "query_type": "keyword", "source_doc_id": "nba_ap"},
        {"qid": "dev-001", "query": "old b", "query_type": "keyword", "source_doc_id": "canada"},
        {"qid": "dev-002", "query": "old c", "query_type": "keyword", "source_doc_id": "nba_ap"},
    ]
    (ev / "queries_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def _set(data_dir: Path, changes: dict[str, dict[str, str]]) -> None:
    p = data_dir / "eval" / "review" / "queries_review.csv"
    with p.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.update(changes.get(r["qid"], {}))
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=review.FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_edit_replace_drop_keep_originals(data_dir: Path) -> None:
    review.export(data_dir)
    _set(
        data_dir,
        {
            "dev-000": {"action": "edit", "new_query": "Heat center record night"},
            "dev-001": {
                "action": "replace",
                "new_query": "Canadian MP defects",
                "new_source_doc_id": "canada",
            },
            "dev-002": {"action": "drop"},
        },
    )
    assert review.apply(data_dir)["dev"] == {"keep": 0, "edit": 1, "replace": 1, "drop": 1}
    ev = data_dir / "eval"
    out = [json.loads(x) for x in (ev / "queries_dev.jsonl").read_text().splitlines()]
    assert [q["qid"] for q in out] == ["dev-000", "dev-001"]
    assert out[0]["query"] == "Heat center record night" and out[0]["original_query"] == "old a"
    assert out[1]["edit_action"] == "replace" and out[1]["original_source_doc_id"] == "canada"
    assert len((ev / "queries_dev_generated.jsonl").read_text().splitlines()) == 3


def test_replace_outside_split_dates_rejected(data_dir: Path) -> None:
    review.export(data_dir)
    # "quake" is published 2026-03-06: a test date, not dev.
    _set(
        data_dir,
        {"dev-000": {"action": "replace", "new_query": "x y", "new_source_doc_id": "quake"}},
    )
    with pytest.raises(ValueError, match="outside"):
        review.apply(data_dir)
