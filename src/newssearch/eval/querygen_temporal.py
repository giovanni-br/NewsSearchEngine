"""Temporal query slice (ADR-024): 20 dev + 20 test queries with temporal intent.

python -m newssearch.eval.querygen_temporal [--split dev|test|all] [--n 20]

- Each query has a query time ``as_of`` = its source article's publish date (end of
  that day). Retrieval for these queries never sees articles published after it.
- Sources: dev = published Mar 3 (so Mar 2 coverage exists), test = Mar 5-6. A source
  is kept only if its story has >= MIN_EARLIER lexically close articles published
  *before* as_of (BM25 on the title >= half the source's own score), i.e. the story
  evolves and recency matters.
- Types cycle latest / recent / now. Rules checked in code (regenerate with feedback,
  up to 3 attempts): querygen.violations (no dates, no headline copy, <= 20 words),
  <= 12 words, and the router must detect temporal intent.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from newssearch.eval.llm import LLMClient, LLMError
from newssearch.eval.pricing import QUERYGEN_MODEL
from newssearch.eval.querygen import (
    MAX_ARTICLE_CHARS,
    MAX_ATTEMPTS,
    GeneratedQuery,
    sample_candidates,
    violations,
)
from newssearch.index.bm25 import BM25Index, file_sha256, to_day
from newssearch.retrieve.temporal import TEMPORAL_TERMS, has_temporal_intent

PROMPT_VERSION = "querygen-temporal-v1"
MIN_EARLIER = 2
SOURCE_DATES = {
    "dev": (date(2026, 3, 3), date(2026, 3, 3)),
    "test": (date(2026, 3, 5), date(2026, 3, 6)),
}
TYPES = ["latest", "recent", "now"]
TYPE_GUIDE = {
    "latest": "asks for the latest news or update on the story, e.g. starting 'latest ...'",
    "recent": "asks what happened recently / this week on the story",
    "now": "asks about the current situation (e.g. 'what is happening now with ...', "
    "'... today')",
}
SYSTEM = (
    "You write realistic search queries with TEMPORAL intent for evaluating a news search "
    "engine. You are given one news article on a developing story. Write ONE query of the "
    "requested type that a user or AI agent would send to get the most recent news on this "
    "story.\n"
    "Rules:\n"
    "- The query must contain a temporal word such as latest, recent, recently, today, "
    "this week, now, current, update, breaking.\n"
    "- At most 12 words. Use your own words; do not copy the headline.\n"
    "- Never include month names, years, days of the month or any other date.\n"
    "- Do not include URLs, the publication name or quotes from the text.\n"
    "- Set suitable=false if the text is not a real news article or the story is not one "
    "that develops over time."
)


@dataclass(frozen=True, slots=True)
class TemporalQuery:
    qid: str
    split: str
    query: str
    query_type: str
    source_doc_id: str
    source_publish_date: str
    as_of: str
    earlier_coverage: int
    model: str
    prompt_version: str


def temporal_violations(query: str, title: str) -> list[str]:
    out = violations(query, "temporal", title)
    if len(query.split()) > 12:
        out.append(f"at most 12 words; this one has {len(query.split())}")
    if not has_temporal_intent(query):
        out.append(f"must contain a temporal word ({', '.join(TEMPORAL_TERMS[:8])}, ...)")
    return out


class EarlierCoverage:
    def __init__(self, index: BM25Index) -> None:
        self.index = index
        self.pos = {d: i for i, d in enumerate(index.doc_ids)}

    def __call__(self, doc_id: str, title: str, as_of: date) -> int:
        scores = self.index.scores(title)
        own = float(scores[self.pos[doc_id]])
        if own <= 0:
            return 0
        close = scores >= 0.5 * own
        return int((close & (self.index.publish_days < to_day(as_of))).sum())


def generate(
    llm: LLMClient, corpus: Path, cov: EarlierCoverage, split: str, n: int, seed: int = 41
) -> tuple[list[TemporalQuery], dict[str, int]]:
    start, end = SOURCE_DATES[split]
    stats = {"tried": 0, "no_earlier_coverage": 0, "unsuitable": 0, "regenerated": 0, "skipped": 0}
    out: list[TemporalQuery] = []
    for r in sample_candidates(corpus, start, end, seed):
        if len(out) >= n:
            break
        title, text, doc_id = str(r["title"]), str(r["text"]), str(r["doc_id"])
        as_of: date = r["publish_date"]  # type: ignore[assignment]
        earlier = cov(doc_id, title, as_of)
        if earlier < MIN_EARLIER:
            stats["no_earlier_coverage"] += 1
            continue
        qtype = TYPES[len(out) % len(TYPES)]
        user = (
            f"Requested query type: {qtype} - {TYPE_GUIDE[qtype]}.\n\n"
            f"<headline>{title}</headline>\n<article>{text[:MAX_ARTICLE_CHARS]}</article>"
        )
        stats["tried"] += 1
        prompt, query, problems, suitable = user, "", ["no attempt"], True
        for _ in range(MAX_ATTEMPTS):
            try:
                g = llm.structured(
                    model=QUERYGEN_MODEL,
                    prompt_version=PROMPT_VERSION,
                    system=SYSTEM,
                    user=prompt,
                    schema=GeneratedQuery,
                    max_tokens=200,
                )
            except LLMError as e:
                logging.warning("llm error on %s: %s", doc_id, e)
                break
            query = " ".join(g.query.split())
            if not g.suitable or not query:
                suitable = False
                break
            problems = temporal_violations(query, title)
            if not problems:
                break
            stats["regenerated"] += 1
            prompt = (
                f"{user}\n\nYour previous query was: {query!r}. It breaks these rules: "
                f"{'; '.join(problems)}. Write a new query that follows every rule."
            )
        if not suitable:
            stats["unsuitable"] += 1
            continue
        if problems:
            stats["skipped"] += 1
            continue
        out.append(
            TemporalQuery(
                qid=f"{split}_temporal-{len(out):03d}",
                split=f"{split}_temporal",
                query=query,
                query_type=qtype,
                source_doc_id=doc_id,
                source_publish_date=as_of.isoformat(),
                as_of=as_of.isoformat(),
                earlier_coverage=earlier,
                model=QUERYGEN_MODEL,
                prompt_version=PROMPT_VERSION,
            )
        )
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} {split} temporal queries; stats={stats}")
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    corpus = data_dir / "corpus" / "articles.parquet"
    index = BM25Index.load(data_dir / "index" / "bm25", expected_corpus_sha256=file_sha256(corpus))
    llm = LLMClient.from_env(data_dir)
    cov = EarlierCoverage(index)
    for split in ["dev", "test"] if args.split == "all" else [args.split]:
        queries, stats = generate(llm, corpus, cov, split, args.n)
        path = data_dir / "eval" / f"queries_{split}_temporal.jsonl"
        path.write_text("".join(json.dumps(asdict(q)) + "\n" for q in queries))
        logging.info("%s_temporal: %d -> %s stats=%s", split, len(queries), path, stats)
    logging.info("llm calls=%d hits=%d spent_total=$%.4f", llm.calls, llm.hits, llm.guard.spent_usd)


if __name__ == "__main__":
    main()
