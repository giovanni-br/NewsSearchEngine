"""Human review of generated queries (ADR-018).

python -m newssearch.eval.review export   # -> data/eval/review/queries_review.csv
python -m newssearch.eval.review apply    # CSV edits -> queries_<split>.jsonl

The CSV shows each query with its source article's title and lead (never retrieval
results or qrels). Edit the ``action`` column (keep | edit | replace | drop): edit
needs ``new_query``; replace needs ``new_query`` and ``new_source_doc_id`` (a source
article from the same split's dates). Apply keeps the generated originals in
queries_<split>_generated.jsonl, records ``original_query`` / ``edited`` on every
row, and reports rule violations of edited queries as warnings (a human may
override a rule, but it is logged).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from newssearch.eval.querygen import SPLITS as DATES
from newssearch.eval.querygen import violations
from newssearch.eval.querygen_hard import hard_violations
from newssearch.index.docstore import DocStore

SPLITS = ["dev", "dev_hard", "test", "test_hard"]
FIELDS = [
    "qid",
    "split",
    "query_type",
    "action",
    "query",
    "new_query",
    "new_source_doc_id",
    "source_title",
    "source_lead",
]


def _read_jsonl(p: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x]


def export(data_dir: Path) -> Path:
    ev = data_dir / "eval"
    store = DocStore(data_dir / "corpus" / "articles.parquet")
    out = ev / "review" / "queries_review.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for split in SPLITS:
            for q in _read_jsonl(ev / f"queries_{split}.jsonl"):
                d = store.get(str(q["source_doc_id"]))
                w.writerow(
                    {
                        "qid": q["qid"],
                        "split": split,
                        "query_type": q["query_type"],
                        "action": "keep",
                        "query": q["query"],
                        "new_query": "",
                        "new_source_doc_id": "",
                        "source_title": d.title,
                        "source_lead": " ".join(d.text.split())[:400],
                    }
                )
    return out


def apply(data_dir: Path) -> dict[str, dict[str, int]]:
    ev = data_dir / "eval"
    store = DocStore(data_dir / "corpus" / "articles.parquet")
    with (ev / "review" / "queries_review.csv").open(newline="") as f:
        rows = {r["qid"]: r for r in csv.DictReader(f)}
    summary: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        gen_path = ev / f"queries_{split}_generated.jsonl"
        cur_path = ev / f"queries_{split}.jsonl"
        if not gen_path.exists():
            gen_path.write_text(cur_path.read_text())  # keep the generated originals once
        counts = {"keep": 0, "edit": 0, "replace": 0, "drop": 0}
        lo, hi = DATES[split.removesuffix("_hard")]
        out = []
        for q in _read_jsonl(gen_path):
            r = rows[str(q["qid"])]
            action = r["action"].strip().lower()
            if action not in counts:
                raise ValueError(f"{q['qid']}: bad action {action!r}")
            counts[action] += 1
            if action == "drop":
                continue
            q = {
                **q,
                "original_query": q["query"],
                "original_source_doc_id": q["source_doc_id"],
                "edited": action in ("edit", "replace"),
                "edit_action": action,
            }
            if action in ("edit", "replace"):
                new = " ".join(r["new_query"].split())
                if not new:
                    raise ValueError(f"{q['qid']}: action={action} but new_query is empty")
                q["query"] = new
                if action == "replace":
                    doc = store.get(r["new_source_doc_id"].strip())
                    if not lo <= doc.publish_date <= hi:
                        raise ValueError(f"{q['qid']}: new source is outside the {split} dates")
                    q["source_doc_id"] = doc.doc_id
                    q["source_publish_date"] = doc.publish_date.isoformat()
                title = store.get(str(q["source_doc_id"])).title
                check = hard_violations if split.endswith("_hard") else violations
                problems = check(new, str(q["query_type"]), title)
                if problems:
                    print(f"WARNING {q['qid']} edited query breaks rules: {problems}")
            out.append(q)
        cur_path.write_text("".join(json.dumps(x) + "\n" for x in out))
        summary[split] = counts
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "apply"])
    args = ap.parse_args()
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    if args.step == "export":
        print(f"review sheet -> {export(data_dir)}")
    else:
        print(json.dumps(apply(data_dir), indent=2))


if __name__ == "__main__":
    main()
