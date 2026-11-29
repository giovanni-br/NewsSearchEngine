"""Hard query slice (ADR-017): 20 dev + 20 test queries, separate from the light set.

python -m newssearch.eval.querygen_hard [--split dev|test|all] [--n 20]

Differences from the light set (querygen-v2):
- Types cycle paraphrase / why / impact: a name-light description of the story, a
  "why" question, and an impact/consequence question.
- Less-covered stories: a candidate source is kept only if few other corpus
  articles are lexically close to it (BM25 with the source title as query: at most
  ``MAX_COVERAGE`` other docs score >= half the source's own score). Uses only the
  corpus, never qrels or eval results.
- Stricter rules checked in code (regenerate with feedback, up to 3 attempts):
  everything in querygen.violations, plus <= 1 capitalized name word after the first
  word, headline Jaccard <= 0.25 and content-word containment < 0.5, and the
  why/impact form.
Light-set queries stay as they are ("light" slice).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import asdict
from pathlib import Path

from newssearch.eval.llm import LLMClient, LLMError
from newssearch.eval.pricing import QUERYGEN_MODEL
from newssearch.eval.querygen import (
    _STOP,
    MAX_ARTICLE_CHARS,
    MAX_ATTEMPTS,
    SPLITS,
    EvalQuery,
    GeneratedQuery,
    _tokens,
    sample_candidates,
    violations,
)
from newssearch.index.bm25 import BM25Index, file_sha256

PROMPT_VERSION = "querygen-hard-v1"
MAX_COVERAGE = 3
TYPES = ["paraphrase", "why", "impact"]
TYPE_GUIDE = {
    "paraphrase": "a description of what happened in plain words, as someone who heard "
    "about it vaguely would search for it, 5-14 words",
    "why": "a question starting with 'Why' about the cause or reason behind the story, "
    "6-16 words",
    "impact": "a question about the impact, effect or consequences of the story for "
    "someone or something, 6-16 words",
}
SYSTEM = (
    "You write HARD but realistic search queries for evaluating a news search engine. You "
    "are given one news article. Write ONE query of the requested type that a user or an "
    "AI agent would plausibly send to find this story.\n"
    "Rules:\n"
    "- Use at most ONE proper name (person, organisation or place); describe the others "
    "generically (e.g. 'a Premier League club', 'the central bank').\n"
    "- Use your own words: avoid the headline's words and phrasing as much as possible.\n"
    "- Never include month names, years, days of the month or any other date.\n"
    "- Do not include URLs, the publication name or quotes from the text.\n"
    "- The article must be a good answer to the query.\n"
    "- Set suitable=false if the text is not a real news article (listings, product pages, "
    "auto-generated stock summaries, navigation text, press-release boilerplate) or is too "
    "thin to support a query."
)
_IMPACT = re.compile(r"\b(impact|effect|affect|consequence|mean for|change for|hurt|help)", re.I)
_CAP = re.compile(r"\b[A-Z][\w'’-]*")


def hard_violations(query: str, query_type: str, title: str) -> list[str]:
    out = violations(query, "hard", title)
    names = _CAP.findall(" ".join(query.split()[1:]))
    if len(names) > 1:
        out.append(f"use at most one proper name; found {', '.join(names)}")
    q, t = _tokens(query), _tokens(title)
    qc = q - _STOP
    if (q and len(q & t) / len(q | t) > 0.25) or (qc and len(qc & t) / len(qc) >= 0.5):
        out.append("too many words from the headline; paraphrase more")
    if query_type == "why" and not query.lower().startswith("why"):
        out.append("a why query must start with 'Why'")
    if query_type == "impact" and not _IMPACT.search(query):
        out.append("an impact query must ask about the impact, effect or consequences")
    return out


class Coverage:
    """How many other corpus docs are lexically close to a source article."""

    def __init__(self, index: BM25Index) -> None:
        self.index = index
        self.pos = {d: i for i, d in enumerate(index.doc_ids)}

    def __call__(self, doc_id: str, title: str) -> int:
        scores = self.index.scores(title)
        own = float(scores[self.pos[doc_id]])
        if own <= 0:
            return 10**9  # title has no indexed terms: unusable
        return int((scores >= 0.5 * own).sum()) - 1


def generate(
    llm: LLMClient, corpus: Path, coverage: Coverage, split: str, n: int, seed: int = 29
) -> tuple[list[EvalQuery], dict[str, int]]:
    start, end = SPLITS[split]
    stats = {"tried": 0, "too_covered": 0, "unsuitable": 0, "regenerated": 0, "skipped": 0}
    out: list[EvalQuery] = []
    for r in sample_candidates(corpus, start, end, seed):
        if len(out) >= n:
            break
        title, text, doc_id = str(r["title"]), str(r["text"]), str(r["doc_id"])
        if coverage(doc_id, title) > MAX_COVERAGE:
            stats["too_covered"] += 1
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
            problems = hard_violations(query, qtype, title)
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
            EvalQuery(
                qid=f"{split}_hard-{len(out):03d}",
                split=f"{split}_hard",
                query=query,
                query_type=qtype,
                source_doc_id=doc_id,
                source_publish_date=r["publish_date"].isoformat(),  # type: ignore[attr-defined]
                model=QUERYGEN_MODEL,
                prompt_version=PROMPT_VERSION,
            )
        )
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} {split} hard queries; stats={stats}")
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
    for split in ["dev", "test"] if args.split == "all" else [args.split]:
        queries, stats = generate(llm, corpus, Coverage(index), split, args.n)
        path = data_dir / "eval" / f"queries_{split}_hard.jsonl"
        path.write_text("".join(json.dumps(asdict(q)) + "\n" for q in queries))
        logging.info("%s_hard: %d queries -> %s stats=%s", split, len(queries), path, stats)
    logging.info("llm calls=%d hits=%d spent_total=$%.4f", llm.calls, llm.hits, llm.guard.spent_usd)


if __name__ == "__main__":
    main()
