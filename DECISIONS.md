# Decisions (lightweight ADRs)

Format: proposed / decided / why / result.

## ADR-001 — Exact-duplicate removal at ingest
- **Proposed:** remove duplicates at ingest, not only at query time.
- **Decided:** SHA-256 over normalized text (NFKC, casefold, whitespace collapsed). The key is the body alone when the normalized body is >= 500 chars (`min_body_chars`, configurable), because wire stories are republished under different headlines. Shorter bodies use title + body. One representative per hash: earliest `published_at`, ties broken by `doc_id`. Near-duplicates are deferred.
- **Why:** syndicated copies waste top-k slots. Exact hashing is simple, deterministic and unit-testable. Short bodies are too generic to identify a story on their own.
- **Result (1 March shard, 6,227 English rows):** 618 removed (9.9%), vs 597 for raw title+text equality. The threshold barely matters (200 / 500 / 1000 chars: 627 / 618 / 605 removed). Real groups are mostly AP syndication across hosts. Problems found:
  - 368 of the removed rows are one bot-wall page ("Confirm that you are not a robot"). This is a cleaning problem, not dedup.
  - The same AP story appears with and without a "MIAMI —" dateline, so it escapes exact matching. This is evidence for near-dup later.

## ADR-002 — Configurable rerank depth
- **Proposed:** set the rerank depth from data instead of fixing it at 20.
- **Decided:** retrieval depth (default 100) and rerank depth (default 20) are config values.
- **Why:** FlashRank is cheap on CPU, so a deeper rerank may improve recall within the latency budget.
- **Result:** pending (sweep on dev, reporting nDCG@10 against p50/p95 latency).

## ADR-003 — BM25 first behind a swappable retriever interface
- **Proposed:** evaluate a hybrid (BM25 + dense) for natural-language agent queries.
- **Decided:** BM25 (title weighted above body) is the first baseline, behind a shared `Retriever` interface. Next experiment: BM25 + dense fused with RRF, adopted only if the paired-bootstrap CI on dev excludes zero.
- **Why:** BM25 is strong, cheap and transparent for news, where entities and named events dominate. The interface keeps the swap a config change.
- **Caveat:** with qrels pooled only from BM25, the eval is biased against any later non-BM25 retriever (see ADR-005).
- **Deferred (user, time constraint):** RRF of BM25 + dense (`bge-small-en-v1.5`, ONNX) with k ∈ {10, 30, 60, 100}, plus RRF(60) + FlashRank. Its top 10 must be judged into the pool before comparing. This is later work, done only if time allows.
- **Result:** pending.

## ADR-004 — Store `published_at` and support optional date filters
- **Decided:** keep `published_at` in the parquet. `/v1/search` accepts an optional `date_from` / `date_to`. No recency boost in v1.
- **Why:** time is a core part of news search. A filter uses only information in the request, so it cannot leak.
- **Result:** pending.

## ADR-005 — Eval set: generated queries, time split, pooled 2/1/0 qrels
- **Decided:**
  - **Corpus:** Infini-News English articles, March 2–6, 2026. Every article is indexed; dates only decide which articles are used as query sources.
  - **Query sources:** dev = March 2–3 (50 queries), buffer = March 4 (no queries), test = March 5–6 (50 queries).
  - **Query generation:** `claude-haiku-4-5-20251001` (structured output, cached, cost guard). Mix of question, keyword, entity and event queries. Never copy the article title.
  - **Judging:** `claude-opus-4-6` (was `claude-opus-4-5-20251101`, unavailable; ADR-014) grades 2/1/0 over a pool of BM25 top-k, reranked top-k and the source article.
- **Why:** there are no public qrels for this corpus. The buffer day reduces events shared between dev and test. Both models' training cutoffs (July / August 2025, as stated) are before March 2026, so neither can answer from memorized coverage of these events.
- **Risks / mitigations:**
  - *Small n:* with 50 queries per split, 95% CIs on nDCG@10 will be wide. Compare systems with a paired bootstrap on per-query differences, not with overlapping intervals.
  - *Lexical bias:* queries written from an article favour BM25. Mitigated by mixed query types and the no-title rule.
  - *Pool bias:* the pool comes from BM25 only, so BM25 is the baseline by design. Before comparing RRF, add its top-k to the pool and judge the new documents. Report judged@10 for every system.
  - *Judge reliability:* hand-label a small sample and report agreement with Opus.
  - *Source = 2 assumption:* the source article is judged like any other document.
  - *Leakage:* query generation never sees test qrels. Settings are frozen in config before scoring test.
- **Result (query generation, prompt `querygen-v1`):** 50 dev + 50 test queries, 12–13 per type in each split. Generation cost $0.18 total.
  - **Sources:** dev = 21 from Mar 2 and 29 from Mar 3; test = 18 from Mar 5 and 32 from Mar 6. At most one source per host. Source articles are capped at 6,000 chars in the prompt.
  - **Rejections:** 26 of 134 articles marked unsuitable by the model, and 8 queries rejected as too close to the title.
  - **Deviations from the prompt:** keyword queries average 6.1 words (asked for 2–5). 10 of 100 queries mention "2026" or "March" despite the no-dates rule.
  - **Lexical bias:** queries are entity-heavy, which favours BM25.
  - Judging not run yet.

## ADR-006 — Corpus selection (English, March 2–6, 2026)
- **Decided:**
  - **Source:** DuckDB (1.4.1; 1.1.3 got HTTP 403 on HF's Xet CDN) over `hf://datasets/ruggsea/infini-news-corpus@7f8fe13b…/data/year=2026/month=03/*.parquet`, pinned to that revision.
  - **Language:** `language_iso639_3 = 'eng'` (inline GlotLID).
  - **Publish date:** `publish_date` between 2026-03-02 and 2026-03-06. Empty or unparseable dates are dropped.
  - **Crawl window:** each article's UTC `warc_date` date must fall between its own `publish_date` and `publish_date + 3 days`.
  - **Pruning:** a constant predicate, `warc_date` in [2026-03-02, 2026-03-10), lets DuckDB skip row groups (shards are sorted by crawl time).
- **Why:** an article's publication is usually crawled within about 2 days, so the window removes re-crawled old pages and keeps the time split trustworthy. Because publish date + 3 days ends at March 9, everything sits inside the March partition.
- **Known gap:** `publish_date` has no time zone. A page dated in a timezone ahead of UTC and crawled the same morning can have a UTC crawl date one day *before* its `publish_date`, and is dropped.
- **Result:** 341,401 English articles in the window (68.3k / 71.7k / 67.1k / 70.1k / 64.3k for March 2–6), from a 65 s remote scan of the counts.
  - On the sample shard the window alone removed 35% of English rows, including nearly all junk: docs.nvidia.com (16% of rows), the regnum.ru bot wall, unsplash and real-estate listings.

## ADR-007 — Cleaning filter
- **Decided:** items 1 and 2 below (item 3 not built).
- **Proposed:**
  1. Drop bodies under 300 normalized chars.
  2. Use a bot-wall / boilerplate phrase list (robot check, enable JavaScript, captcha, access denied, subscribe to continue…) applied only to bodies under 1,000 chars. On long bodies these phrases are mostly real content: the "404" matches had a median body length of 3,157.
  3. Log, but don't drop, the hosts with the most repeated titles.
- **Result:** pending.

## ADR-008 — Predeclared eval metrics
- **Decided:**
  - **Primary metric:** nDCG@10 with linear gain (trec_eval convention). The ideal ranking uses all judged docs for the query.
  - **Secondary metrics:** Recall@100 and MRR@10 (relevant = grade >= 1), plus judged@10 to make pool bias visible. Unjudged docs count as 0.
  - **CIs:** 95% percentile bootstrap over queries (10k resamples, seed 0).
  - **System comparisons:** paired bootstrap on per-query differences. A change is adopted only if that CI excludes 0.
- **Why:** declared before any dev numbers exist, so the metrics can't be chosen to fit the result.
- **Result:** pending.

## ADR-009 — API and LLM-call plumbing
- **Decided:**
  - **API:** FastAPI with pydantic schemas (`extra="forbid"`, `k` ≤ 50, `date_from` ≤ `date_to`). Corpus and index load once at startup, and startup fails on a corpus checksum mismatch.
  - **Timeout:** 504 after `NEWS_REQUEST_TIMEOUT_S` (default 2 s). The worker thread is not cancelled.
  - **Snippet:** the sentence with the most query-term overlap, extended up to 300 chars.
  - **Reranker:** an `IdentityReranker` placeholder until FlashRank.
  - **LLM cache:** SQLite, keyed by SHA-256 of the canonical request (model, prompt version, messages, schema, params).
  - **Cost guard:** refuses any uncached call whose worst-case cost would exceed the USD budget. Prices are injected, to be filled from the Anthropic pricing docs when the client is wired.
- **Result:** 48 tests pass, including the E2E test (fixture → ingest → index → API).

## ADR-010 — Drop template-body pages (failed extractions)
- **Proposed:** the first full ingest showed dedup merging different articles. One host's pages shared one body (menu, disclaimer or nav text) under many titles: 192 Motley Fool transcripts in one group, mostly goal.com and on3.com overall.
- **Decided:** before dedup, drop every row whose normalized body appears on the same host under ≥ 3 distinct normalized titles (`template_min_titles`, configurable). Option A of A/B/C. B (index title + description only) and C (keep them) were rejected.
- **Why:** the body is not the article, so it pollutes BM25 and produces menu-text snippets. Requiring a single host spares syndication, where one body appears across many hosts.
- **Result:** 9,576 rows dropped. Duplicates removed fell from 50,319 to 42,378. **Final corpus 275,723** (55.8k / 58.0k / 53.3k / 56.5k / 52.2k for March 2–6).

## ADR-011 — BM25 index build and retrieval latency (baseline)
- **Config:** k1 = 1.5, b = 0.75, title_boost = 2, stem = on. corpus_sha256 `2732fd28…`.
- **Build:** 275,723 docs, 530,877-term vocabulary, 66 s, 7.3 GB peak RSS, 493 MB on disk. Serving RSS ≈ 0.65 GB with the index loaded.
- **Retrieval latency** (20 fixed queries × 5 repeats, ms, p50 / p95):

  | filter \ k | 10 | 100 | 1000 |
  |---|---|---|---|
  | none | 0.46 / 0.87 | 0.45 / 0.90 | 1.04 / 1.49 |
  | 1 day | 0.65 / 0.94 | 0.69 / 1.10 | 1.29 / 1.51 |
  | 3 days | 0.72 / 1.16 | 0.81 / 1.16 | 1.39 / 1.82 |
  | 5 days | 0.69 / 1.17 | 0.77 / 1.08 | 1.38 / 1.79 |

- **Reading:** the date mask adds about 0.2–0.3 ms, and the filter width barely matters because the mask runs over the full score vector. k matters only at 1000, where the sort cost shows. Retrieval is far below any timeout, so the latency budget belongs to the reranker.
- **Sanity:** spot-checked queries return on-topic results, and the 1-day filter returned only that day.
- **Observation:** near-duplicates are visible in the top 3 (three versions of the LeBron field-goal record story). This is expected, since near-dup is deferred.

## ADR-012 — Query generation prompt v2 with hard rules checked in code
- **Proposed:** v1 queries broke the prompt (long keyword queries, dates), which inflated BM25's lexical advantage.
- **Decided** (`querygen-v2`):
  - Keyword queries must have 2–5 words, and no query may exceed 20 words.
  - No month names, years, numeric or ordinal dates.
  - No headline copy. This means a substring of the title, Jaccard > 0.5, or ≥ 80% headline words when the query has ≥ 4 content words. Short 2–3-word entity queries may share headline words.
  - The prompt asks to include only the essential names. This rule is prompt-only, because a code check for "essential" would be unreliable.
  - A violating query is regenerated with the violation as feedback, up to 3 attempts, then the article is skipped.
- **Why:** prompt instructions alone were not followed. Rules checked in code are deterministic and auditable.
- **Result:**
  - Run against v1, the v2 rules would have rejected 34 of 100 queries (16 keyword length, 17 date, 12 headline copy).
  - v2 output: 50 dev + 50 test, 0 violations. Keyword queries average 4.8 / 4.5 words. 67 regenerations and 7 articles skipped after 3 attempts.
  - Cumulative LLM spend $0.46 of the $10 budget.
  - v1 files are kept as `queries_*_v1.jsonl`, and both versions are in the cache.

## ADR-013 — FlashRank reranker: model and input length
- **Decided so far:** FlashRank (ONNX, CPU) behind the `Reranker` interface. It is selected by `NEWS_RERANKER=none|flashrank` and `NEWS_RERANK_MODEL` and scores "title. body[:max_chars]". The model is `ms-marco-MiniLM-L-12-v2`, chosen by the user.
- **Latency** (16 CPUs, 20 fixed non-eval queries × 3 repeats, rerank only, ms p50 / p95):

  | model | max_length | depth 10 | depth 20 | depth 50 |
  |---|---|---|---|---|
  | MiniLM-L-12 | 512 | 498 / 597 | 1105 / 1483 | 2874 / 3147 |
  | MiniLM-L-12 | 256 | – | 508 / 748 | – |
  | MiniLM-L-12 | 128 | – | 188 / 291 | – |
  | TinyBERT-L-2 | 512 | 43 / 70 | 55 / 69 | 157 / 198 |

- **Flag:** my earlier estimate of 100–300 ms for MiniLM-L-12 at depth 20 was wrong by about 4× at 512 tokens. At 512 tokens, depth 20 nearly hits the 2 s API timeout, and depth 50 exceeds it.
- **Decided:** `max_length` = 256 tokens with the body cut to 1,000 chars, giving about 0.5 s p50 and 0.75 s p95 at depth 20. This is the system that goes into the judging pool. 512 is too close to the timeout, and 128 drops most of the lead. 128-token MiniLM and TinyBERT can be compared on dev later, with judged@10 showing any pool gaps.
- **Result:** pending.

## ADR-014 — Judge model: Opus 4.6 instead of Opus 4.5
- **Proposed:** `claude-opus-4-5-20251101` and the `claude-opus-4-5` alias return 404 on this API account. Haiku 4.5 is available.
- **Decided:** `claude-opus-4-6`, at the same price ($5 / $25 per MTok).
- **Why:** it is the only available Opus released (2026-02-04, from the Models API) before the March 2–6, 2026 corpus window, so its training data cannot contain these events. The other Opus models (4.7, 4.8, 5, 5.5) were released in April–September 2026. Exact training cutoffs are not verified; the release date is an upper bound.
- **Result:** pending.

## ADR-015 — Docker image, compose, and CI
- **Decided:**
  - **Image:** one multi-stage image. The base is `python:3.12.8-slim-bookworm` with uv 0.11.14, and `uv sync --frozen` installs the pinned deps from `uv.lock`. The FlashRank MiniLM-L-12 model is baked in at build. The image runs as non-root uid 10001 and carries a `GIT_SHA` build arg.
  - **Targets:** `runtime` (API by default, ingest via command override) and `test` (runtime + dev deps + tests).
  - **Build context:** `.dockerignore` is an allowlist, so `.env`, `.aws`, `data/` and `models/` never enter it.
  - **Compose:** `api` service, plus an `ingest` one-shot job (profile `jobs`, run with `docker compose run --rm ingest`) on the shared `news-data` volume. The API mounts it read-only and refuses to start on a missing or mismatched index.
  - **CI** (GitHub Actions, every push):
    - lint (ruff check + format), mypy strict, unit + e2e tests;
    - the eval smoke test (fixture corpus + hand qrels, quality floor, no exact rankings);
    - Docker: build the test image, run e2e + smoke inside it with `--network none`, build the runtime image tagged with the git SHA, and assert it runs as non-root.
  - **No paid API calls in CI:** no secrets are referenced and `ANTHROPIC_API_KEY` is set to empty.
- **Result:** locally, the test image built and 8 e2e/smoke tests passed inside it offline, including the baked-FlashRank test. The runtime image built at 1.8 GB on disk (434 MB content). The non-root check could not be run locally: `docker run` started failing silently on this machine, even for `alpine echo hi`, after the first successful run.
- **Update (root cause found):** Docker is the **snap** package. Snap confinement gives it a private `/tmp`, and the tool harness redirects shell stdout to a file under `/tmp/claude-…`, so any Docker command writing directly to that stdout exits 1 with no output. Piping through `cat` works. This is not an issue for a user's terminal.
- **Verified afterwards:**
  - The runtime image runs as uid 10001 (non-root), with the model baked in.
  - `docker compose run --rm ingest` (seeded with the cached remote selection) rebuilt the corpus and index in the container in 3 minutes. The final count is 275,723, and the **corpus sha256 is identical to the frozen one**, so ingest is deterministic.
  - `docker compose up -d api` reports healthy; a search returned `reranked: true` in 311 ms, and a bad request returned 422.
  - Removed a stray `__MACOSX` folder from the baked model directory.

## ADR-016 — Dev pilot results (BM25 vs BM25 + FlashRank), flagged
- **Setup:** 50 dev queries (`querygen-v2`). Pool = BM25 top 10 ∪ FlashRank top 10 ∪ source article: 687 docs, 13.7 per query. Judged by Opus 4.6 (`judge-v1`), 10 articles per call, for $2.17. Grades: 320 ×2, 109 ×1, 258 ×0. Config: BM25 k1 = 1.5, b = 0.75, title boost 2, stem; FlashRank MiniLM-L-12, 256 tokens, depth 20.
- **Result (dev, 95% bootstrap CIs):**

  | system | nDCG@10 | MRR@10 | Recall@100 | judged@10 | p50 / p95 latency |
  |---|---|---|---|---|---|
  | BM25 | 0.907 [0.866, 0.942] | 1.000 | 0.994 | 1.000 | 0.6 / 1.0 ms |
  | BM25 + FlashRank | 0.954 [0.934, 0.971] | 1.000 | 0.994 | 1.000 | 480 / 661 ms |

  Paired difference in nDCG@10: **+0.047 [+0.016, +0.085]**, CI excludes 0. W/L/T = 21/9/20. The largest per-type gains are keyword (0.831 → 0.939) and question (0.892 → 0.949), descriptive only.
- **Flag — the eval is near its ceiling, and two metrics carry no information:**
  - **MRR@10 = 1.000 for both systems:** BM25's top-1 is relevant for 50/50 queries, and the source article is BM25's rank 1 for 28/50.
  - **Recall@100 ≈ 0.994 is an artifact:** the pool comes only from the systems' top 10s, so judged relevant docs are inside both top-100s by construction.
  - **Absolute nDCG is likely optimistic:** 25 of 50 queries have ≥ 10 judged relevant docs, so unjudged relevant docs beyond the pool would raise the ideal DCG. The paired comparison is less affected.
  - **Cause:** the queries are easy, entity-rich, single-story queries, with a median of 9.5 relevant docs per query. That matches the lexical-bias risk logged in ADR-005.
- **Cost per query:** at query time, no API cost; FlashRank latency is above. Eval cost: query generation ≈ $0.003 and judging ≈ $0.043 per dev query.
- **Decision on next steps:** pending (user).

## ADR-017 — Hard query slice (20 dev + 20 test), separate from the light set
- **Proposed:** the light set is near its ceiling (ADR-016).
- **Decided** (user): add a hard slice and keep the existing queries as the "light" slice. The pool stays at the top 10 per system; the user does not expect a deeper BM25 pool to help.
  - **Prompt:** `querygen-hard-v1`. Query types cycle paraphrase / why / impact.
  - **Rules checked in code** (regenerate with feedback, up to 3 attempts):
    - all v2 rules;
    - at most 1 capitalized name word after the first word;
    - headline Jaccard ≤ 0.25 and content-word containment < 0.5;
    - why queries start with "Why"; impact queries ask about an impact or effect.
  - **Less-covered stories:** a source is kept only if at most 3 other corpus docs score at least half its own BM25 score for its title. This uses only the corpus.
- **Result (generation):** 20 dev + 20 test, cost $0.10. About 70% of candidates were rejected as too covered. 29 regenerations, 7 articles skipped. Some queries are underspecified (e.g. "football team scores late winner for third consecutive league victory"), which is realistic for vague searches.
- **Result (dev_hard, n = 20, judged for $0.87):** grades 37 ×2 / 73 ×1 / 170 ×0. The light slice had 320 / 109 / 258.

  | system | nDCG@10 | MRR@10 | latency p50 / p95 |
  |---|---|---|---|
  | BM25 | 0.746 [0.672, 0.815] | 0.927 | 0.9 / 1.1 ms |
  | BM25 + FlashRank | 0.855 [0.768, 0.926] | 0.932 | 465 / 598 ms |

  - Paired difference: **+0.110 [+0.002, +0.199]**, W/L/T = 16/3/1. Significant, but the lower bound is near 0 at n = 20.
  - Combined dev (light + hard, n = 70): BM25 0.861 [0.821, 0.897], FlashRank 0.926 [0.894, 0.951], difference **+0.065 [+0.026, +0.103]**.
- **Flag:**
  - BM25 still ranks the hard queries' source article first in 12/20 (top 10 in 17/20). Less-covered stories have few lexical competitors, so the source is easy to find even with paraphrased queries. The added difficulty shows up in grading (far fewer grade-2 docs), not in finding the source.
  - Recall@100 is still a pool artifact (0.988).
- Cumulative LLM spend: $3.60 of the $10 budget.

## ADR-018 — Manual review of dev queries
- **Proposed:** on hand review, the user found queries that made no sense.
- **Decided** (user):
  - **Backup:** all eval files were first copied to `data/eval/backups/2026-11-29_before_manual_edits/`.
  - **Rewrites, same source:** dev-016, 022, 037, 040, 044. Drafted by Claude, approved by the user. Problems: awkward wording, a retrospective article, a factually wrong query (claimed a strike on a nuclear facility), a how-to question rather than news, and garbled facts.
  - **New source article and query:** dev-000, 009, 019, 038. The originals were press releases or a finance aggregator. Replacements are the next articles from the same seeded sampler on dev dates, one per host, newswire hosts excluded, with queries from the same Haiku `querygen-v2` pipeline. The first dev-009 replacement (an auto-generated Fintel analyst note) was skipped at the user's request.
  - **Logging:** every change goes through `eval/review.py` (actions keep / edit / replace / drop). Each row records `original_query`, `original_source_doc_id` and `edit_action`. The generated originals are kept in `queries_<split>_generated.jsonl`. A replacement source must fall within the split's dates.
  - **Unchanged:** test, test_hard and dev_hard. No test system outputs exist yet.
- **Result:**
  - The changed queries were re-run and re-judged: 82 of 98 judge calls hit the cache, and the re-judging cost $0.37. Cumulative spend $4.00.
  - **Light dev (n = 50):** BM25 0.918 [0.878, 0.952], FlashRank 0.952 [0.927, 0.972], paired difference **+0.034 [−0.004, +0.075]**, which is no longer significant. W/L/T = 20/10/20. Before the edits it was +0.047 [+0.016, +0.085].
  - **Combined dev (light + hard, n = 70):** BM25 0.869 [0.829, 0.905], FlashRank 0.924 [0.891, 0.951], difference **+0.055 [+0.014, +0.096]**, significant.
  - The 9 edited queries move in both directions (e.g. dev-019: BM25 0.99 vs FlashRank 0.56; dev-037: 0.72 vs 0.92).
- **Open:** which dev set is the adoption criterion of ADR-003 (light only, or light + hard). The hard slice was added after the first results, so choosing combined is a post-hoc choice and must be stated as such.

## ADR-019 — Load test: the reranker path collapses under concurrency (flagged)
- **Setup:** API run locally with uvicorn, 1 worker (Docker could not run containers on this machine; ADR-015), on 16 logical CPUs. The 20 fixed non-eval queries are cycled with k = 10. The server timeout is 2 s and the client timeout 10 s.
- **Result:**

  | config | concurrency | p50 | p95 | throughput | timeout rate |
  |---|---|---|---|---|---|
  | BM25 + FlashRank | 1 | 471 ms | 702 ms | 2.0 rps | 0% |
  | BM25 + FlashRank | 4 | 1337 ms | 1659 ms | 2.9 rps | 0% |
  | BM25 + FlashRank | 8 | – | – | 0.03 rps | **99.2%** (119/120 got 504) |
  | BM25 only | 1 | 5.5 ms | 7.3 ms | 179 rps | 0% |
  | BM25 only | 4 | 18.3 ms | 27.4 ms | 213 rps | 0% |
  | BM25 only | 8 | 41.2 ms | 63.3 ms | 188 rps | 0% |

- **Diagnosis:**
  1. The reranker is CPU-bound, and onnxruntime 1.32 defaults to one intra-op thread per core for every call. Concurrent reranks oversubscribe the CPU, so going from concurrency 1 to 4 raises throughput only from 2.0 to 2.9 rps while latency triples.
  2. A timed-out request's worker thread is not cancelled (a known limitation from ADR-009). At concurrency 8 every request passes 2 s, the abandoned reranks keep the CPU busy, and every new request times out too. The API stays stuck in this overloaded state rather than recovering.
- **Decision:** pending (user).

## ADR-020 — Reranker admission control with BM25 fallback
- **Proposed:** the reranker path collapsed at concurrency 8 (ADR-019).
- **Decided** (user):
  - At most `rerank_concurrency` = 2 reranks in flight (a bounded semaphore).
  - A request waits up to `rerank_queue_wait_s` = 0.3 s for a slot. It also skips reranking if less than `min_rerank_budget_s` = 0.6 s is left before its deadline (2 s request timeout). In both cases it serves the BM25 order instead of an error.
  - Each FlashRank ONNX session is capped at cpu_count / concurrency = 8 intra-op threads.
  - The response has a new field, `reranked: bool`.
  - All settings are configurable via `NEWS_RERANK_CONCURRENCY` and `NEWS_RERANK_QUEUE_WAIT_S`.
  - 4 unit tests cover a free slot, busy slots giving a fast fallback, a deadline too close, and the identity reranker.
- **Result** (same setup as ADR-019, 120 requests per level):

  | concurrency | p50 | p95 | throughput | timeout rate | reranked |
  |---|---|---|---|---|---|
  | 1 | 308 ms | 378 ms | 3.2 rps | 0% | 100% |
  | 4 | 353 ms | 817 ms | 7.3 rps | 0% | 50% |
  | 8 | 335 ms | 826 ms | 18.0 rps | 0% | 20% |

  - Before (ADR-019): 471 / 702 ms at concurrency 1, and a 99.2% timeout rate at concurrency 8.
  - Single-request latency also dropped (471 → 308 ms p50): 8 threads per session beat 16 hyperthreads.
- **Trade-off:**
  - Under load most requests get BM25 quality (dev light nDCG@10 0.918, against 0.952 reranked). Rerank capacity is about 3.5 reranks/s.
  - A fallback costs up to the 0.3 s queue wait, which is why fallback p50 is about 330 ms rather than about 5 ms. A shorter wait gives faster fallbacks but fewer reranks.


## ADR-021 — Config frozen before scoring test
- **Decided** (user):
  - **Adoption criterion:** combined dev (light + hard, n = 70). **This is a post-hoc choice:** the hard slice was added after the first dev results. On that set FlashRank passes ADR-003's rule, at +0.055 [+0.014, +0.096] nDCG@10.
  - **Frozen system:** BM25 (k1 = 1.5, b = 0.75, title boost 2, stem) → top 100 → FlashRank MiniLM-L-12 (256 tokens, depth 20), with admission control (2 slots, 0.3 s wait, BM25 fallback) and a 2 s timeout.
  - **Recorded in** `config/frozen.env` (no secrets), together with the corpus sha256 and the ingest settings.
  - **Guard:** `eval.systems` refuses test splits unless `NEWS_FROZEN=1`, the corpus sha matches, and the saved index's BM25 config equals the frozen values.
- **Test protocol** (scored once, no changes afterwards):
  - Run BM25 and BM25 + FlashRank on test (light, 50) and test_hard (20). Pool = top 10 of each ∪ source. Judge with Opus 4.6 using `judge-v1`.
  - Report nDCG@10 (primary), MRR@10, Recall@100 and judged@10 with 95% CIs, and the paired difference per slice and combined.
  - The offline quality run reranks every query, so it is the quality *with* reranking. Under load, only part of the traffic is reranked (ADR-020).
- **Result (test, scored once with the frozen config; judging cost $3.03, cumulative $7.03):**

  | slice | BM25 nDCG@10 | BM25 + FlashRank nDCG@10 | paired difference | W/L/T |
  |---|---|---|---|---|
  | light (n = 50) | 0.897 [0.852, 0.935] | 0.950 [0.931, 0.968] | **+0.053 [+0.022, +0.090]** | 30/7/13 |
  | hard (n = 20) | 0.686 [0.553, 0.804] | 0.759 [0.612, 0.879] | +0.073 [−0.075, +0.197], not significant | 12/5/3 |
  | combined (n = 70) | 0.837 [0.782, 0.886] | 0.896 [0.847, 0.935] | **+0.059 [+0.011, +0.103]** | 42/12/16 |

  - **MRR@10:** combined 0.913 → 0.964. On the hard slice it is 0.771 → 0.875, so it is no longer saturated there.
  - **Recall@100** (a pool artifact): 0.974 for both systems.
  - **judged@10:** 1.0 everywhere.
  - **Offline latency,** reranking every query: FlashRank p50 468 ms, p95 886 ms.
  - **Test vs combined dev:** the dev gain (+0.055) reproduces on test (+0.059). The hard slice is harder on test (BM25 0.686 vs 0.746 on dev), and its CI is too wide at n = 20 to conclude on its own.
- **Incident:** a second, concurrent judge process ran on test from 19:12 to 19:17. Its log was overwritten, so the logged run shows 45 cache hits out of 97 calls. Cache keys are exact (model, prompt version, query, articles), so the judgments are identical, each was billed once, and no other process saw test labels.


## ADR-022 — Human check of the LLM judge
- **Decided:** 30 dev pairs (light + hard), stratified by the judge's grade (10 each of 2/1/0, seed 7) and shuffled. The sheet is blind: it shows the query plus exactly the title and text the judge saw (1,500 chars), and the judge's grades and reasons are kept in `key.json`. Metrics: exact agreement, binary agreement (grade ≥ 1), quadratic-weighted Cohen's kappa, and the confusion matrix.
- **Why:** every reported number depends on Opus 4.6's grades. Stratifying makes sure each grade is checked. Because of it, agreement is measured on a balanced sample, not on the natural grade distribution.
- **Result** (30 pairs labelled by the user in `review.html`; agreement in `agreement.json`):
  - **Agreement:** exact 53%, binary (relevant vs not) **77%** [60%, 90%], quadratic-weighted kappa **0.55** [0.28, 0.76] (bootstrap 95% CIs).
  - **Confusion matrix** (rows human 2/1/0, columns judge 2/1/0): [[9, 6, 2], [1, 2, 3], [0, 2, 5]].
  - These fall **below the 0.6 kappa / 80% binary bar** set before labelling, and the CIs are wide at n = 30.
  - **The judge is systematically stricter:** human > judge in 11 of 14 disagreements, with mean grade 1.33 (human) vs 1.00 (judge). The judge's reasons show it requires the query's specific aspect (e.g. downgrading Hendrickson free-agency articles that don't mention the Panthers), where the human grades topical relevance.
  - **Implication:**
    - Absolute nDCG values are tied to a strict, aspect-level notion of relevance; a topical grader would score both systems higher.
    - The judge's strictness applies to both systems alike, so the paired comparison is less exposed, but 30 pairs cannot establish that it is unbiased between systems.
    - Report the paired results with this caveat. A rubric calibration (e.g. few-shot examples from these labels) and a larger human sample are the next steps.
- **Reconciliation** (user, after seeing the judge's grades and reasons):
  - **Changes:** 7 of the user's labels were revised as labelling errors, written to `label_sheet_reconciled.csv` (originals kept in `label_sheet_graded.csv` and noted per row). p11, p16, p18, p06 and p26 → 0; p03 and p27 → 1.
  - **Reconciled agreement:** exact 77%, binary 93%, quadratic kappa 0.84.
  - **These figures are not blind:** labels revised after seeing the judge's answers move toward it. **The blind figures (77% binary, kappa 0.55) remain the headline.** The reconciled figures show that most disagreements were human labelling errors, not judge errors. The remaining 7 disagreements are mostly the judge requiring the specific aspect (human 2 vs judge 1).

## ADR-023 — Shareable eval artifacts
- **Decided** (user):
  - **Commit** `eval_artifacts/`, produced by `python -m newssearch.eval.export_artifacts`: queries, qrels, pools, runs (doc_id rankings), scores, benchmarks, human labels, and article titles / host / date for the referenced doc_ids.
  - **Never committed:** article text or excerpts, judge prompts, the LLM cache, judge reasons (free text that can paraphrase articles), or URLs.
- **Why:** reviewers can re-score and audit every number without redistributing publisher text.
- **Result:**
  - 45 files, 2.3 MB.
  - The automatic scan (forbidden keys, strings over 400 chars) passed.
  - An independent check of 5,801 article-body snippets against the export found 1 match, which was another article's headline quoted inside a body (a title, so allowed).

## ADR-024 — Freshness: temporal-intent router + relevance × freshness blend, temporal slice
- **Proposed** (user): compare against freshness, using exponential decay triggered by temporal terms and a linear combination with relevance, plus a temporal evaluation slice. The budget was raised to $15.
- **Decided:**
  - **Router** (`retrieve/temporal.py`): a pure regex over temporal terms (latest, recent, today, this week, breaking, update, current, now, …). "new" and "just" are excluded: "new" fired 7/140 on existing queries, all false positives ("New York"). After the change the router fires on **0/140** non-temporal eval queries.
  - **Blend** (`rerank/freshness.py`): `final = α·minmax(relevance) + (1−α)·0.5^(age/half_life)`. It reorders the reranked top 20 only, and only when the router fires.
  - **Query time:** the API takes `as_of` (default: the newest indexed day). Articles after `as_of` are always excluded. The response carries `freshness_applied` and `as_of`.
  - **Temporal slice** (`querygen-temporal-v1`): 20 dev (sources Mar 3) + 20 test (Mar 5–6), with as_of = the source's publish day. Sources must have ≥ 2 earlier lexically close articles. Rules are checked in code: no dates, no headline copy, ≤ 12 words, router must fire. Cost $0.09.
  - **Time-aware judge** (`judge-temporal-v1`): the judge sees the query time and each article's publish date; grade 2 = relevant **and** the latest state.
  - **Pool:** BM25 top 10 ∪ FlashRank top 20 ∪ source. This covers every blend config (proved by `test_temporal_pool_contains_every_blend_top10`). The measured judged@10 is 1.000 for all 11 temporal runs, and no query returns fewer than 10 results. Note that 1.0 is expected for systems that were pooled, so it is a sanity check, not evidence that the qrels are complete.
  - **Judge-free freshness metrics:** mean age@10 and Fresh@10 (share of the top 10 published on the as_of day).
  - **Grid on dev:** α ∈ {0.8, 0.6, 0.4} × half-life ∈ {1, 2} days.
  - **Selection rule** (as in ADR-003): the highest nDCG@10 among configs whose paired CI vs FlashRank excludes 0 → **α = 0.8, half-life 1 day**, frozen in `config/frozen.env` before test.
- **Result:**

  | split | system | nDCG@10 | age@10 | Fresh@10 | Δ nDCG vs FlashRank |
  |---|---|---|---|---|---|
  | dev_temporal (20) | BM25 + FlashRank | 0.902 [0.858, 0.945] | 0.39 d | 0.61 | – |
  | dev_temporal (20) | blend α 0.8, h 1 | 0.931 [0.897, 0.960] | 0.27 d | 0.73 | +0.028 [+0.005, +0.057] |
  | test_temporal (20) | BM25 | 0.878 [0.822, 0.928] | 1.12 d | 0.40 | −0.010 [−0.045, +0.020] |
  | test_temporal (20) | BM25 + FlashRank | 0.888 [0.847, 0.925] | 1.15 d | 0.40 | – |
  | test_temporal (20) | **blend α 0.8, h 1** | **0.927 [0.898, 0.953]** | **0.78 d** | **0.54** | **+0.039 [+0.003, +0.077]** |

  - **Dev grid:** every blend beat FlashRank (+0.015 to +0.029), but only the α = 0.8 configs were significant. Picking 1 of 6 makes the dev numbers optimistic; the test result is the honest one.
  - **Added latency** (measured from the runs): median 22 µs (dev) and 63 µs (test), max 80 µs. Latency is dominated by the FlashRank path.
  - **Judging cost:** $1.26 dev + $1.27 test. Cumulative LLM spend $9.64 of the $15 budget.
- **Caveats:**
  1. Dev ages are only 0 or 1 day (as_of Mar 3, corpus starts Mar 2), while test allows up to 4. The weak dev signal still transferred.
  2. `publish_date` has day granularity, so freshness ranks whole days.
  3. About 7 of the 20 dev temporal queries are about the Iran–Israel war, the dominant developing story of that week.
  4. The time-aware rubric is a different prompt, so its nDCG is comparable only within the temporal slice.
  5. The router is keyword-based: it misses implicit temporal intent ("Iran ceasefire talks") and can fire on idioms.

## ADR-025 — Regression tests and coverage gate for freshness and serving
- **Proposed** (user): the judged@10 claim and the freshness config were overstated (asserted, not tested), and the freshness module had no API integration or coverage tests.
- **Decided:**
  - **Validation:** `FreshnessConfig` rejects α outside [0, 1] and half-life ≤ 0 (the user's validation was kept; a duplicate was removed).
  - **Pure helpers:** `service_config()` (settings → pipeline config) and `temporal_pool()`.
  - **Regression tests:**
    - blend edge cases: empty, single hit, α = 0, huge half-life, future-dated docs, only-reorders;
    - pool completeness for every grid config;
    - judged@k edges: short ranking, empty, k = 0;
    - **the frozen config yields α = 0.8 and half-life 1 d in the service**, while the default leaves the blend off;
    - every key in `config/frozen.env` is read by the code, which catches typos that would silently fall back to defaults.
  - **API integration tests:** a temporal query with `as_of` turns the blend on and excludes future articles; a non-temporal query leaves it off; an invalid `as_of` gives 422; the blend is off by default; a timeout gives 504; an unknown reranker fails at startup.
  - **Coverage gate in CI** (`pytest-cov` 6.0.0): serving + core-logic modules (api, retrieve, freshness, dedup, clean, BM25 index, metrics) must be ≥ 95%. Eval/LLM scripts and CLIs are excluded from the gate.
- **Result:**
  - 121 tests pass (unit + e2e + smoke).
  - Gated coverage is 98%; `freshness.py` and `temporal.py` are at 100%.
  - The remaining misses are the FlashRank build branch, covered only inside the Docker image by the baked-model e2e test.

## ADR-026 — Code review fixes and README restructure
- **Proposed** (user): review the code for critical logic problems and good practice, and make the project more professional.
- **Findings and fixes** (each with a regression test in `tests/unit/test_review_fixes.py`):
  1. **Rerank cost depended on k.** `head = hits[:max(rerank_depth, k)]`, so `k = 50` reranked 50 docs (about 2.5× latency, and it silently broke the frozen depth 20). The head is now fixed at `rerank_depth`, the BM25 tail is appended, and the freshness blend applies to the head only.
  2. **The LLM budget was not shared across processes.** Each process read the spend once at startup; two concurrent judge runs had happened (ADR-021). The guard now re-reads the shared SQLite ledger before every uncached call.
  3. **`assert` used for control flow / data checks** (`service.py`, `temporal_eval.py`, `source.py`). These are stripped under `python -O`. Replaced with explicit checks that raise.
  4. **No config validation.** `ServiceConfig` now rejects depths < 1, rerank depth > retrieve depth, concurrency < 1 and negative waits. `service_config()` rejects a timeout ≤ 0, and a timeout ≤ the minimum rerank budget when a reranker is on (it would never run).
- **Polish:**
  - The `score` semantics are documented (ordering within one response only).
  - `/health` reports the API version and `GIT_SHA`.
  - One log line per search, recording query length, never query text.
- **Checked and not a problem:** FlashRank `rerank()` is safe with 2 concurrent slots. It only calls `tokenizer.encode_batch` and `session.run`; tokenizer settings are fixed at init.
- **README:** a results summary up front and three Mermaid diagrams (architecture, query flow, evaluation protocol), validated with the Mermaid 11.4.1 parser against a deliberately broken control diagram. Also an API reference, a configuration table and the project layout.
- **Result:** 129 tests pass. Gated coverage is 98%. Ruff and strict mypy are clean.
