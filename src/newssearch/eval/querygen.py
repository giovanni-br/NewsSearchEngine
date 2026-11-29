"""Generate dev/test queries from source articles (ADR-005).

python -m newssearch.eval.querygen [--split dev|test|all] [--n 50]

- Sources are sampled from the corpus by publish date: dev = Mar 2-3, test = Mar 5-6
  (Mar 4 is a buffer). Fixed seed; >= 1000 body chars; at most one source per host.
- Query types cycle question / keyword / entity / event for a balanced mix.
- The model may mark an article unsuitable (not news, listings, auto-generated
  finance); those are skipped.
- Hard rules are checked in code (``violations``): keyword queries have 2-5 words;
  no month names, years or numeric dates; no copy of the headline. A query that
  breaks a rule is regenerated with the violation as feedback (up to
  MAX_ATTEMPTS); if it still fails, the article is skipped.
- Generation sees only the source article: never qrels or retrieval results.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from newssearch.eval.llm import LLMClient, LLMError
from newssearch.eval.pricing import QUERYGEN_MODEL

PROMPT_VERSION = "querygen-v2"
MAX_ATTEMPTS = 3  # first try + 2 regenerations with feedback
MAX_ARTICLE_CHARS = 6000  # cost bound; the query targets the main story (lead)
SPLITS: dict[str, tuple[date, date]] = {
    "dev": (date(2026, 3, 2), date(2026, 3, 3)),
    "test": (date(2026, 3, 5), date(2026, 3, 6)),
}
QueryType = Literal["question", "keyword", "entity", "event"]
TYPES: list[QueryType] = ["question", "keyword", "entity", "event"]

TYPE_GUIDE: dict[str, str] = {
    "question": "a natural-language question a person or AI agent would ask, 6-16 words",
    "keyword": "a short keyword query like one typed into a search box: 2 to 5 words, " "no more",
    "entity": "a query centred on the main person, organisation or place plus what they did, "
    "3-8 words",
    "event": "a description of the event itself (what happened, roughly where), 4-10 words",
}

SYSTEM = (
    "You write realistic search queries for evaluating a news search engine. You are given "
    "one news article. Write ONE query of the requested type that a user or an AI agent "
    "would plausibly send to find news about this article's main story.\n"
    "Rules:\n"
    "- Do not copy the headline or reuse its phrasing; paraphrase with your own words, as a "
    "searcher who has not read the article would.\n"
    "- Never include month names, years, days of the month or any other date, even if the "
    "article mentions them.\n"
    "- Include only the names that are essential to identify the story (usually one or "
    "two); leave out secondary people, organisations and places.\n"
    "- The query must be about the main story, specific enough that this article is a good "
    "answer, but other articles on the same story could also be good answers.\n"
    "- Do not include URLs, the publication name or quotes from the text.\n"
    "- Set suitable=false if the text is not a real news article (listings, product pages, "
    "auto-generated stock summaries, navigation text, press-release boilerplate) or is "
    "too thin to support a query."
)


class GeneratedQuery(BaseModel):
    suitable: bool = Field(description="false if the text is not a usable news article")
    query: str = Field(description="the search query; empty if not suitable")


@dataclass(frozen=True, slots=True)
class EvalQuery:
    qid: str
    split: str
    query: str
    query_type: str
    source_doc_id: str
    source_publish_date: str
    model: str
    prompt_version: str


_WORD = re.compile(r"\w+")


def _tokens(s: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(s)}


_STOP = set(
    "a an the of in on at to for and or with as by from is are was were be has have had "
    "what who why how when where which did does do will can after over amid".split()
)


def too_close_to_title(
    query: str, title: str, max_jaccard: float = 0.5, max_containment: float = 0.8
) -> bool:
    """Headline copy: substring of the title, high word overlap (Jaccard), or a query of
    >= 4 content words that mostly reuses headline words. Short 2-3 word entity queries
    may share words with the headline."""
    q, t = _tokens(query), _tokens(title)
    if not q:
        return True
    if " ".join(_WORD.findall(query.casefold())) in " ".join(_WORD.findall(title.casefold())):
        return True
    if len(q & t) / len(q | t) > max_jaccard:
        return True
    qc = q - _STOP
    return len(qc) >= 4 and len(qc & t) / len(qc) >= max_containment


_MONTHS = (
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec"
).split()
_DATE_PATTERNS = [
    re.compile(r"\b(?:19|20)\d{2}\b"),  # years
    re.compile(r"\b\d{1,4}[/.-]\d{1,2}(?:[/.-]\d{1,4})?\b"),  # 3/5, 2026-03-05, 05.03
    re.compile(r"\b\d{1,2}(?:st|nd|rd|th)\b", re.IGNORECASE),  # 5th
]


def violations(query: str, query_type: str, title: str) -> list[str]:
    """Hard rules every generated query must satisfy (empty list = valid)."""
    out: list[str] = []
    n_words = len(query.split())
    if query_type == "keyword" and not 2 <= n_words <= 5:
        out.append(f"keyword queries must have 2 to 5 words; this one has {n_words}")
    if n_words > 20:
        out.append(f"queries must have at most 20 words; this one has {n_words}")
    words = {w.casefold() for w in _WORD.findall(query)}
    months = sorted(words & set(_MONTHS))
    if months:
        out.append(f"queries must not contain month names ({', '.join(months)})")
    if any(p.search(query) for p in _DATE_PATTERNS):
        out.append("queries must not contain years or dates")
    if too_close_to_title(query, title):
        out.append("the query copies or closely paraphrases the headline")
    return out


def sample_candidates(
    corpus: Path, start: date, end: date, seed: int, min_chars: int = 1000
) -> list[dict[str, object]]:
    t = pq.read_table(corpus, columns=["doc_id", "hostname", "title", "text", "publish_date"])
    rows = [
        r
        for r in t.to_pylist()
        if start <= r["publish_date"] <= end and len(r["text"] or "") >= min_chars and r["title"]
    ]
    rows.sort(key=lambda r: r["doc_id"])  # deterministic before shuffling
    random.Random(seed).shuffle(rows)
    seen_hosts: set[str] = set()
    out = []
    for r in rows:
        if r["hostname"] in seen_hosts:
            continue
        seen_hosts.add(r["hostname"])
        out.append(r)
    return out


def generate_split(
    llm: LLMClient, corpus: Path, split: str, n: int, seed: int = 13
) -> tuple[list[EvalQuery], dict[str, int]]:
    start, end = SPLITS[split]
    stats = {
        "tried": 0,
        "unsuitable": 0,
        "regenerated": 0,
        "rule_violation_skipped": 0,
        "llm_error": 0,
    }
    out: list[EvalQuery] = []
    for r in sample_candidates(corpus, start, end, seed):
        if len(out) >= n:
            break
        qtype = TYPES[len(out) % len(TYPES)]
        title, text = str(r["title"]), str(r["text"])
        user = (
            f"Requested query type: {qtype} - {TYPE_GUIDE[qtype]}.\n\n"
            f"<headline>{title}</headline>\n<article>{text[:MAX_ARTICLE_CHARS]}</article>"
        )
        stats["tried"] += 1
        query, problems, suitable = "", ["no attempt"], True
        prompt = user
        for attempt in range(MAX_ATTEMPTS):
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
                logging.warning("llm error on %s: %s", r["doc_id"], e)
                stats["llm_error"] += 1
                break
            query = " ".join(g.query.split())
            if not g.suitable or not query:
                suitable = False
                break
            problems = violations(query, qtype, title)
            if not problems:
                break
            stats["regenerated"] += 1
            prompt = (
                f"{user}\n\nYour previous query was: {query!r}. It breaks these rules: "
                f"{'; '.join(problems)}. Write a new query that follows every rule."
            )
            logging.info("attempt %d rejected %r: %s", attempt + 1, query, problems)
        if not suitable:
            stats["unsuitable"] += 1
            continue
        if problems:
            stats["rule_violation_skipped"] += 1
            continue
        out.append(
            EvalQuery(
                qid=f"{split}-{len(out):03d}",
                split=split,
                query=query,
                query_type=qtype,
                source_doc_id=str(r["doc_id"]),
                source_publish_date=r["publish_date"].isoformat(),  # type: ignore[attr-defined]
                model=QUERYGEN_MODEL,
                prompt_version=PROMPT_VERSION,
            )
        )
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} {split} queries generated; stats={stats}")
    return out, stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--n", type=int, default=50)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data_dir = Path(os.environ.get("NEWS_DATA_DIR", "data"))
    llm = LLMClient.from_env(data_dir)
    out_dir = data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ["dev", "test"] if args.split == "all" else [args.split]:
        queries, stats = generate_split(
            llm, data_dir / "corpus" / "articles.parquet", split, args.n
        )
        path = out_dir / f"queries_{split}.jsonl"
        path.write_text("".join(json.dumps(asdict(q)) + "\n" for q in queries))
        logging.info("%s: %d queries -> %s stats=%s", split, len(queries), path, stats)
    logging.info(
        "llm calls=%d cache_hits=%d spent_total=$%.4f budget=$%.2f",
        llm.calls,
        llm.hits,
        llm.guard.spent_usd,
        llm.guard.budget_usd,
    )


if __name__ == "__main__":
    main()
