"""Render the blind label sheet as a self-contained review page (ADR-022).

python -m newssearch.eval.judge_check_html   # -> data/eval/judge_check/review.html

Open the file in a browser. Grades are kept in the browser's localStorage and
exported as a CSV with the same columns as label_sheet.csv (your_grade filled), which
`python -m newssearch.eval.judge_check score --sheet <file>` reads. The page never
contains the judge's grades.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

TEMPLATE = Path(__file__).parent / "templates" / "review.html"


def render(data_dir: Path) -> Path:
    out_dir = data_dir / "eval" / "judge_check"
    with (out_dir / "label_sheet.csv").open(newline="") as f:
        pairs = [
            {k: r[k] for k in ("pair_id", "query", "title", "text")} for r in csv.DictReader(f)
        ]
    payload = json.dumps(pairs, ensure_ascii=False).replace("</", "<\\/")
    out = out_dir / "review.html"
    out.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload), encoding="utf-8"
    )
    return out


def main() -> None:
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    print(f"review page -> {render(data_dir).resolve()}")


if __name__ == "__main__":
    main()
