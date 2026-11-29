"""Export shareable eval artifacts to eval_artifacts/ (ADR-023).

python -m newssearch.eval.export_artifacts

Allowlist only: queries, qrels, pools, runs (doc_id rankings), scores, benchmarks,
human labels, and article *titles* (+ host, publish date) for referenced doc_ids.
Never: article text or excerpts (text, source_lead, lead), judge prompts or the LLM
cache, or judge reasons (free text that may paraphrase articles). A final scan
rejects the export if any forbidden key or long free-text string slipped through.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any

from newssearch.index.docstore import DocStore

SPLITS = ["dev", "dev_hard", "test", "test_hard", "dev_temporal", "test_temporal"]
FORBIDDEN_KEYS = {"text", "body", "source_lead", "lead", "reason", "judge_reason", "user", "system"}
MAX_STR = 400  # longer strings would suggest free text / excerpts


def _jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x]


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in obj))
    else:
        path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def _scan(obj: Any, where: str) -> None:
    if isinstance(obj, dict):
        bad = FORBIDDEN_KEYS & set(obj)
        if bad:
            raise ValueError(f"{where}: forbidden keys {bad}")
        for k, v in obj.items():
            _scan(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan(v, f"{where}[{i}]")
    elif isinstance(obj, str) and len(obj) > MAX_STR:
        raise ValueError(f"{where}: string of {len(obj)} chars (possible excerpt)")


def export(data_dir: Path, out: Path) -> list[Path]:
    ev = data_dir / "eval"
    if out.exists():
        shutil.rmtree(out)
    doc_ids: set[str] = set()

    for split in SPLITS:
        for suffix in ("", "_generated", "_v1"):
            p = ev / f"queries_{split}{suffix}.jsonl"
            if p.exists():
                rows = _jsonl(p)
                doc_ids |= {r["source_doc_id"] for r in rows}
                doc_ids |= {
                    r["original_source_doc_id"] for r in rows if "original_source_doc_id" in r
                }
                _write(out / "queries" / p.name, rows)
        for name in (f"qrels_{split}.json", f"pool_{split}.json", f"report_{split}.json"):
            p = ev / name
            if p.exists():
                obj = json.loads(p.read_text())
                if name.startswith(("qrels", "pool")):
                    for v in obj.values():
                        doc_ids |= set(v)
                _write(out / name.split("_")[0] / name, obj)
        for p in sorted((ev / "runs").glob(f"{split}_*.json")):
            if split in ("dev", "test") and p.stem.removeprefix(f"{split}_").startswith(
                ("hard_", "temporal_")
            ):
                continue  # belongs to the dev_hard / dev_temporal split
            name = p.stem.removeprefix(f"{split}_")
            if name in ("bm25", "bm25+flashrank") or name.startswith("fresh_"):
                run = json.loads(p.read_text())
                run["system_name"] = run.pop("system")  # "system" is reserved for prompts
                for ranking in run["rankings"].values():
                    doc_ids |= set(ranking[:10])
                _write(out / "runs" / p.name, run)

    for p in sorted(ev.glob("report_*+*.json")):  # combined slices, e.g. test+test_hard
        _write(out / "report" / p.name, json.loads(p.read_text()))

    review = ev / "review"
    for name in ("rewrites_dev.json",):
        if (review / name).exists():
            _write(out / "review" / name, json.loads((review / name).read_text()))
    rep = review / "replacement_sources_dev.json"
    if rep.exists():
        keep = ("query", "source_doc_id", "source_publish_date", "title", "host")
        _write(
            out / "review" / rep.name,
            {k: {f: v[f] for f in keep if f in v} for k, v in json.loads(rep.read_text()).items()},
        )

    jc = ev / "judge_check"
    if (jc / "key.json").exists():
        key = json.loads((jc / "key.json").read_text())
        sheets = {
            "blind": jc / "label_sheet_graded.csv",
            "reconciled": jc / "label_sheet_reconciled.csv",
        }
        grades: dict[str, dict[str, dict[str, str]]] = {}
        for tag, path in sheets.items():
            if path.exists():
                with path.open(newline="") as f:
                    grades[tag] = {r["pair_id"]: r for r in csv.DictReader(f)}
        labels = []
        for pid, k in sorted(key.items()):
            blind = grades.get("blind", {}).get(pid, {})
            rec = grades.get("reconciled", {}).get(pid, {})
            labels.append(
                {
                    "pair_id": pid,
                    "qid": k["qid"],
                    "doc_id": k["doc_id"],
                    "query": blind.get("query", ""),
                    "title": blind.get("title", ""),
                    "judge_grade": k["judge_grade"],
                    "human_grade_blind": blind.get("your_grade"),
                    "human_grade_reconciled": rec.get("your_grade"),
                    "notes": rec.get("notes", blind.get("notes", "")),
                }
            )
            doc_ids.add(k["doc_id"])
        _write(out / "judge_check" / "labels.jsonl", labels)
        for tag in ("blind", "reconciled"):
            p = jc / f"agreement_{tag}.json"
            if p.exists():
                a = json.loads(p.read_text())
                a["disagreements"] = [
                    {f: d[f] for f in ("pair_id", "query", "title", "human", "judge")}
                    for d in a["disagreements"]
                ]
                _write(out / "judge_check" / p.name, a)

    bench = data_dir / "bench"
    for p in sorted(bench.glob("*.json")):
        _write(out / "bench" / p.name, json.loads(p.read_text()))
    for src, dst in (
        (data_dir / "corpus" / "manifest.json", out / "corpus_manifest.json"),
        (data_dir / "index" / "bm25" / "stats.json", out / "index_stats.json"),
    ):
        if src.exists():
            _write(dst, json.loads(src.read_text()))

    store = DocStore(data_dir / "corpus" / "articles.parquet")
    docs = []
    for d in sorted(doc_ids):
        doc = store.get(d)
        docs.append(
            {
                "doc_id": d,
                "title": doc.title,
                "hostname": doc.hostname,
                "publish_date": doc.publish_date.isoformat(),
            }
        )
    _write(out / "docs_titles.jsonl", docs)

    files = sorted(p for p in out.rglob("*") if p.is_file())
    for p in files:
        obj = _jsonl(p) if p.suffix == ".jsonl" else json.loads(p.read_text())
        _scan(obj, str(p.relative_to(out)))
    return files


def main() -> None:
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    out = Path("eval_artifacts")
    files = export(data_dir, out)
    total = 0
    for p in files:
        size = p.stat().st_size
        total += size
        print(f"{size / 1024:9.1f} KB  {p}")
    print(
        f"{total / 1024:9.1f} KB  total, {len(files)} files; scan passed (no text/excerpts/prompts)"
    )


if __name__ == "__main__":
    main()
