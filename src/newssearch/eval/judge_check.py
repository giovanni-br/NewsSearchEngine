"""Human check of the LLM judge (ADR-022).

python -m newssearch.eval.judge_check export   # -> data/eval/judge_check/label_sheet.csv (blind)
python -m newssearch.eval.judge_check score    # agreement once your_grade is filled in

30 dev pairs (light + hard), stratified by the judge's grade (10 each of 2/1/0),
shuffled with a fixed seed. The sheet shows exactly what the judge saw (query, title,
text cut to ARTICLE_CHARS) and never the judge's grade, which is kept in key.json.
Agreement: exact, binary (relevant = grade >= 1), quadratic-weighted Cohen's kappa,
and the 3x3 confusion matrix.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

from newssearch.eval.judge import ARTICLE_CHARS
from newssearch.index.docstore import DocStore

SPLITS = ["dev", "dev_hard"]
PER_GRADE = 10
SEED = 7


def quadratic_kappa(a: list[int], b: list[int], k: int = 3) -> float:
    n = len(a)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        obs[x][y] += 1
    ra = [sum(r) for r in obs]
    cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * ra[i] * cb[j] / n
    return 1.0 - num / den if den else 1.0


def export(data_dir: Path) -> Path:
    ev = data_dir / "eval"
    store = DocStore(data_dir / "corpus" / "articles.parquet")
    pairs: list[dict[str, object]] = []
    for split in SPLITS:
        queries = {
            json.loads(x)["qid"]: json.loads(x)
            for x in (ev / f"queries_{split}.jsonl").read_text().splitlines()
        }
        for line in (ev / f"judgments_{split}.jsonl").read_text().splitlines():
            j = json.loads(line)
            pairs.append({**j, "query": queries[j["qid"]]["query"]})
    rng = random.Random(SEED)
    chosen = []
    for grade in (2, 1, 0):
        pool = sorted(
            (p for p in pairs if p["grade"] == grade), key=lambda p: (p["qid"], p["doc_id"])
        )
        chosen += rng.sample(pool, PER_GRADE)
    rng.shuffle(chosen)
    out_dir = ev / "judge_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    key = {}
    with (out_dir / "label_sheet.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["pair_id", "query", "title", "text", "your_grade", "notes"]
        )
        w.writeheader()
        for i, p in enumerate(chosen, start=1):
            d = store.get(str(p["doc_id"]))
            pid = f"p{i:02d}"
            key[pid] = {
                "qid": p["qid"],
                "doc_id": p["doc_id"],
                "judge_grade": p["grade"],
                "judge_reason": p["reason"],
            }
            w.writerow(
                {
                    "pair_id": pid,
                    "query": p["query"],
                    "title": d.title,
                    "text": " ".join(d.text.split())[:ARTICLE_CHARS],
                    "your_grade": "",
                    "notes": "",
                }
            )
    (out_dir / "key.json").write_text(json.dumps(key, indent=1))
    return out_dir / "label_sheet.csv"


def score(data_dir: Path, sheet: Path | None = None) -> dict[str, object]:
    out_dir = data_dir / "eval" / "judge_check"
    key = json.loads((out_dir / "key.json").read_text())
    with (sheet or out_dir / "label_sheet.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["your_grade"].strip()]
    human = [int(r["your_grade"]) for r in rows]
    judge = [int(key[r["pair_id"]]["judge_grade"]) for r in rows]
    if any(g not in (0, 1, 2) for g in human):
        raise SystemExit("your_grade must be 0, 1 or 2")
    n = len(rows)
    confusion = [
        [sum(1 for h, j in zip(human, judge, strict=True) if h == a and j == b) for b in (2, 1, 0)]
        for a in (2, 1, 0)
    ]
    report = {
        "n_labeled": n,
        "exact_agreement": sum(h == j for h, j in zip(human, judge, strict=True)) / n,
        "binary_agreement": sum((h >= 1) == (j >= 1) for h, j in zip(human, judge, strict=True))
        / n,
        "quadratic_kappa": quadratic_kappa(human, judge),
        "confusion_rows_human_2_1_0_cols_judge_2_1_0": confusion,
        "disagreements": [
            {
                "pair_id": r["pair_id"],
                "query": r["query"],
                "title": r["title"],
                "human": h,
                "judge": j,
                "judge_reason": key[r["pair_id"]]["judge_reason"],
                "notes": r["notes"],
            }
            for r, h, j in zip(rows, human, judge, strict=True)
            if h != j
        ],
    }
    (out_dir / "agreement.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "score"])
    ap.add_argument("--sheet", type=Path, default=None, help="graded CSV (e.g. from review.html)")
    args = ap.parse_args()
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    if args.step == "export":
        print(f"label sheet -> {export(data_dir)}")
    else:
        r = score(data_dir, args.sheet)
        print(json.dumps({k: v for k, v in r.items() if k != "disagreements"}, indent=2))
        for d in r["disagreements"]:  # type: ignore[attr-defined]
            print(
                f"  {d['pair_id']} human={d['human']} judge={d['judge']} | {d['query']} | "
                f"{d['title'][:60]} | judge: {d['judge_reason']}"
            )


if __name__ == "__main__":
    main()
