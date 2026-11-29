"""LLM relevance judging for the pool (ADR-005/014), Opus 4.6, graded 2/1/0.

python -m newssearch.eval.judge --split dev

- Up to ``GROUP_SIZE`` articles per call (option A) with *absolute* grades per article.
- Articles are shuffled per query with a seed derived from the qid, so position in
  the prompt is unrelated to any system's rank; the source article is not marked.
- Each article is shown as title + body[:ARTICLE_CHARS].
- The judge sees only the query and the articles: never which system retrieved
  them, nor which one was the query's source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from newssearch.eval.llm import LLMClient
from newssearch.eval.pricing import JUDGE_MODEL
from newssearch.eval.systems import load_queries
from newssearch.index.docstore import DocStore

PROMPT_VERSION = "judge-v1"
GROUP_SIZE = 10
ARTICLE_CHARS = 1500

SYSTEM = (
    "You are an expert relevance assessor for a news search engine. You receive a search "
    "query and several news articles. Grade EACH article independently on this absolute "
    "scale. Do not compare articles with each other, and do not try to spread the grades:"
    " every article may get the same grade.\n"
    "2 = highly relevant: the article is mainly about what the query asks for and would "
    "satisfy the searcher.\n"
    "1 = partially relevant: the article is about a closely related story or covers the "
    "query's topic only in part or in passing; a searcher might find it somewhat useful.\n"
    "0 = not relevant: a different story or topic, or it only shares a few words with the "
    "query.\n"
    "Judge only from the text shown (it may be truncated). Return one grade per article id, "
    "with a reason of at most 15 words."
)


class Grade(BaseModel):
    article_id: int
    grade: Literal[0, 1, 2]
    reason: str = Field(description="at most 15 words")


class Judgments(BaseModel):
    grades: list[Grade]


class JudgeError(RuntimeError):
    pass


def shuffled(qid: str, doc_ids: list[str]) -> list[str]:
    seed = int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16)
    out = sorted(doc_ids)
    random.Random(seed).shuffle(out)
    return out


def groups(items: list[str], size: int = GROUP_SIZE) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def validate(j: Judgments, n: int) -> dict[int, Grade]:
    by_id = {g.article_id: g for g in j.grades}
    if sorted(by_id) != list(range(1, n + 1)) or len(j.grades) != n:
        raise JudgeError(f"expected ids 1..{n}, got {[g.article_id for g in j.grades]}")
    return by_id


def render(query: str, docs: list[tuple[str, str]]) -> str:
    parts = [f"<query>{query}</query>"]
    for i, (title, text) in enumerate(docs, start=1):
        parts.append(
            f'<article id="{i}">\n<title>{title}</title>\n'
            f"<text>{' '.join(text.split())[:ARTICLE_CHARS]}</text>\n</article>"
        )
    return "\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "dev_hard", "test", "test_hard"])
    ap.add_argument("--max-queries", type=int, default=None, help="trial on the first N")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    store = DocStore(data_dir / "corpus" / "articles.parquet")
    pool: dict[str, list[str]] = json.loads(
        (data_dir / "eval" / f"pool_{args.split}.json").read_text()
    )
    queries = {q["qid"]: q for q in load_queries(data_dir, args.split)}
    llm = LLMClient.from_env(data_dir)

    qrels: dict[str, dict[str, int]] = {}
    log: list[dict[str, object]] = []
    for qid in sorted(pool)[: args.max_queries]:
        qrels[qid] = {}
        for group in groups(shuffled(qid, pool[qid])):
            docs = [store.get(d) for d in group]
            user = render(queries[qid]["query"], [(d.title, d.text) for d in docs])
            j = llm.structured(
                model=JUDGE_MODEL,
                prompt_version=PROMPT_VERSION,
                system=SYSTEM,
                user=user,
                schema=Judgments,
                max_tokens=60 * len(group) + 200,
            )
            by_id = validate(j, len(group))
            for i, doc_id in enumerate(group, start=1):
                qrels[qid][doc_id] = by_id[i].grade
                log.append(
                    {
                        "qid": qid,
                        "doc_id": doc_id,
                        "grade": by_id[i].grade,
                        "reason": by_id[i].reason,
                    }
                )
        logging.info("%s judged %d docs (spent $%.3f)", qid, len(pool[qid]), llm.guard.spent_usd)

    suffix = "" if args.max_queries is None else f"_trial{args.max_queries}"
    (data_dir / "eval" / f"qrels_{args.split}{suffix}.json").write_text(json.dumps(qrels, indent=1))
    (data_dir / "eval" / f"judgments_{args.split}{suffix}.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in log)
    )
    grades = [g for q in qrels.values() for g in q.values()]
    logging.info(
        "qrels: %d judgments, grade counts 2/1/0 = %d/%d/%d; calls=%d hits=%d spent_total=$%.3f",
        len(grades),
        grades.count(2),
        grades.count(1),
        grades.count(0),
        llm.calls,
        llm.hits,
        llm.guard.spent_usd,
    )


if __name__ == "__main__":
    main()
