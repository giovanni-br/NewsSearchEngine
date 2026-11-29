# News Search Engine

A user or an AI agent sends a query and gets back ranked news articles with query-biased snippets.

- **Corpus:** Infini-News, English articles published 2026-03-02 to 2026-03-06. That is 275,723 articles after cleaning and dedup.
- **Pipeline:** BM25 retrieval, a cross-encoder reranker, and an optional freshness blend for time-sensitive queries.
- **Evaluation:** LLM-judged pooled qrels with 95% bootstrap CIs.
- **Decisions:** every one is recorded as an ADR in [DECISIONS.md](DECISIONS.md) (ADR-001 … ADR-026), with its trade-off and result.

## Results at a glance

Test results, each scored once with the config frozen beforehand (`config/frozen.env`). Values are nDCG@10 with 95% CIs.

| slice | BM25 | BM25 + FlashRank | paired Δ |
|---|---|---|---|
| light, n = 50 | 0.897 [0.852, 0.935] | 0.950 [0.931, 0.968] | +0.053 [+0.022, +0.090] |
| hard, n = 20 | 0.686 [0.553, 0.804] | 0.759 [0.612, 0.879] | +0.073 [−0.075, +0.197] |
| **combined, n = 70** | 0.837 [0.782, 0.886] | 0.896 [0.847, 0.935] | **+0.059 [+0.011, +0.103]** |
| temporal, n = 20 (vs + freshness blend) | – | 0.888 [0.847, 0.925] | **+0.039 [+0.003, +0.077]** |

**Serving:**

| mode | p50 | p95 | throughput (16 vCPU) | timeouts |
|---|---|---|---|---|
| BM25 only | 5.5 ms | 7.3 ms | ~200 rps | – |
| BM25 + reranker | 308 ms | 378 ms | – | – |
| BM25 + reranker, concurrency 8 | – | – | 18 rps | 0% (BM25 fallback, flagged per response) |

At serving time there are no API fees; the only cost is CPU.

## Architecture

```mermaid
flowchart LR
    subgraph job["ingest job · one-shot (docker compose run ingest)"]
        direction TB
        HF[("Infini-News on HF<br/>parquet, pinned revision")] --> SEL["DuckDB selection<br/>English · published Mar 2–6<br/>crawl lag ≤ 3 days"]
        SEL --> CLEAN["clean<br/>short · bot-wall · template-body pages"]
        CLEAN --> DEDUP["exact dedup<br/>SHA-256 of normalized body"]
        DEDUP --> IDX["bm25s index<br/>title ×2 + body, stemmed"]
    end

    VOL[("news-data volume<br/>articles.parquet + manifest<br/>BM25 index + corpus sha256")]
    DEDUP --> VOL
    IDX --> VOL

    subgraph api["api service · FastAPI (docker compose up api)"]
        direction TB
        EP["POST /v1/search<br/>GET /health"] --> PIPE["SearchService<br/>retrieve → rerank → freshness → snippets"]
    end

    VOL -- "read-only; startup fails if the<br/>index ≠ corpus checksum" --> api
    CLIENT(["user / AI agent"]) <--> EP
```

Modules (`src/newssearch/`) have clear boundaries: `ingest`, `index`, `retrieve`, `rerank`, `api` and `eval`. Retrievers and rerankers each implement one interface (`retrieve/base.py`, `rerank/base.py`) and are selected by config.

### Query flow

```mermaid
flowchart TD
    Q["SearchRequest<br/>query · k · date_from/date_to · as_of"] --> CLAMP["date filter<br/>date_to = min(date_to, as_of)<br/>no article after the query time"]
    CLAMP --> BM25["BM25 top-100<br/>date filter = score mask"]
    BM25 --> HEAD["head = top-20 · tail = ranks 21+"]
    HEAD --> SLOT{"rerank slot free within 0.3 s<br/>and ≥ 0.6 s left before deadline?"}
    SLOT -- yes --> RR["FlashRank MiniLM-L-12<br/>256 tokens · 8 threads"]
    SLOT -- "no (busy / late / error)" --> FB["keep BM25 order<br/>reranked = false"]
    RR --> ROUTER{"temporal intent?<br/>latest · today · update …"}
    FB --> ROUTER
    ROUTER -- yes --> BLEND["blend head<br/>0.8·relevance + 0.2·0.5^(age/1 d)<br/>freshness_applied = true"]
    ROUTER -- no --> MERGE
    BLEND --> MERGE["head + tail → top-k"]
    MERGE --> SNIP["query-biased snippets"]
    SNIP --> R["SearchResponse<br/>results · reranked · freshness_applied · as_of · took_ms"]
```

A 2 s request timeout returns 504. Because of admission control, overload falls back to BM25 instead of timing out (ADR-019/020).

## Evaluation protocol

```mermaid
flowchart LR
    SRC["source articles<br/>dev: Mar 2–3 · test: Mar 5–6<br/>(Mar 4 buffer)"] --> GEN["query generation<br/>Haiku 4.5 · rules checked in code<br/>light · hard · temporal slices"]
    GEN --> REV["human review<br/>9 dev queries fixed, originals logged"]
    REV --> RUN["run systems<br/>BM25 · + FlashRank · + freshness grid"]
    RUN --> POOL["pool = system tops ∪ source"]
    POOL --> JUDGE["LLM judge · Opus 4.6<br/>2/1/0, blind to system, shuffled<br/>structured · cached · budgeted"]
    JUDGE --> MET["nDCG@10 · MRR · judged@10 · Fresh@10<br/>bootstrap CIs · paired Δ"]
    MET --> DEV{"dev: choose config<br/>(CI must exclude 0)"}
    DEV --> FREEZE["config/frozen.env"]
    FREEZE --> TEST["test: scored once"]
    JUDGE -. "30 blind human labels" .-> HUMAN["judge check<br/>kappa 0.55 blind · 0.84 reconciled"]
```

- **Queries:**
  - **Light slice:** 50 + 50 (question / keyword / entity / event).
  - **Hard slice:** 20 + 20 (paraphrase / why / impact; name-light; stories with little coverage).
  - **Temporal slice:** 20 + 20 (latest / recent / now; developing stories). Each query has an `as_of` query time.
  - **Rules checked in code:** keyword queries have 2–5 words, no dates, and no headline copy. A query that breaks a rule is regenerated with the violation as feedback.
- **Judging:** pool = BM25 top 10 ∪ FlashRank top 10 (top 20 on the temporal slice, which covers every blend config) ∪ the source article. Opus 4.6 grades 2/1/0. The temporal slice uses a time-aware rubric that sees the query time and the publish dates.
- **Metrics:**
  - **Primary:** nDCG@10.
  - **Also reported:** MRR@10, Recall@100 and judged@10, all with 95% bootstrap CIs. Comparisons use a paired bootstrap.
  - **Caveats:** Recall@100 is a pool artifact and MRR is saturated on the light slice (ADR-016). judged@10 = 1 is a sanity check for pooled systems, not evidence that the qrels are complete.
- **Leakage controls:**
  - Query generation only sees the source article.
  - Retrieval never returns articles published after `as_of`.
  - Configs are chosen on dev and frozen in `config/frozen.env`. Test runs refuse to start unless that config, the corpus checksum and the BM25 parameters all match.
- **Shareable artifacts:** queries, qrels, pools, runs, reports, benchmarks and human labels are in [`eval_artifacts/`](eval_artifacts). They contain no article text, excerpts or judge prompts (ADR-023).

### Detailed results

- **Dev, combined n = 70:** +0.055 [+0.014, +0.096]. This was the adoption criterion; choosing it was post hoc, see ADR-021.
- **MRR@10, combined test:** 0.913 → 0.964.
- **Recall@100:** 0.974 for both systems (pool artifact).
- **Temporal test, BM25 + FlashRank → + freshness blend (α = 0.8, half-life 1 day):**
  - nDCG@10 0.888 → 0.927;
  - mean age of the top 10: 1.15 → 0.78 days;
  - Fresh@10: 0.40 → 0.54.

**Load test** (2 rerank slots, 0.3 s queue wait; ADR-020):

| concurrency | p50 | p95 | throughput | timeouts | reranked |
|---|---|---|---|---|---|
| 1 | 308 ms | 378 ms | 3.2 rps | 0% | 100% |
| 4 | 353 ms | 817 ms | 7.3 rps | 0% | 50% |
| 8 | 335 ms | 826 ms | 18.0 rps | 0% | 20% |

Eval cost was about $0.003 per query for generation and $0.04 per query for judging. Total LLM spend was $9.64.

## Run

```bash
docker compose build                     # one image: pinned deps, model baked in, non-root
docker compose run --rm ingest           # select -> clean -> dedup -> BM25 index (news-data volume)
docker compose up -d api                 # http://localhost:8000, settings from config/frozen.env
```

Without Docker:

```bash
uv sync
uv run --env-file config/frozen.env python -m newssearch.ingest all
uv run --env-file config/frozen.env python -m newssearch.index
uv run --env-file config/frozen.env uvicorn newssearch.api.app:create_app --factory
```

## API

`POST /v1/search`

```json
{"query": "latest Iran war oil prices", "k": 3, "as_of": "2026-03-05"}
```

| field | type | notes |
|---|---|---|
| `query` | string, 1–512 chars | required |
| `k` | int, 1–50 | default 10 |
| `date_from`, `date_to` | date | inclusive, on publish date |
| `as_of` | date | query time (end of day). Later articles are excluded and freshness is measured from it. Default: the newest indexed day |

The response has `results[]`, each with `rank`, `doc_id`, `title`, `url`, `source`, `published_at`, `score` and `snippet`. It also carries these fields:
- `reranked`: `false` when BM25 order was served (reranker off, busy or out of time);
- `freshness_applied` and `as_of`;
- `retriever`, `reranker`, `took_ms` and `corpus_sha256`.

`score` is only meaningful for ordering within one response. Unknown fields, `k` out of range, or `date_from > date_to` return 422, and a timeout returns 504.

`GET /health` returns the status, version, git SHA, doc count, corpus checksum, retriever, reranker and BM25 parameters.

## Configuration

All settings are environment variables. Secrets (the Anthropic key, used only for eval) live only in `.env`, which is git-ignored. The frozen values are in [`config/frozen.env`](config/frozen.env).

| variable | frozen value | ADR |
|---|---|---|
| `NEWS_BM25_K1` / `NEWS_BM25_B` / `NEWS_BM25_TITLE_BOOST` | 1.5 / 0.75 / 2 | 003, 011 |
| `NEWS_RERANKER` / `NEWS_RERANK_MODEL` | flashrank / ms-marco-MiniLM-L-12-v2 | 013 |
| `NEWS_RERANK_DEPTH` / `NEWS_RERANK_MAX_LENGTH` | 20 / 256 | 002, 013 |
| `NEWS_RERANK_CONCURRENCY` / `NEWS_RERANK_QUEUE_WAIT_S` | 2 / 0.3 | 020 |
| `NEWS_FRESHNESS_ALPHA` / `NEWS_FRESHNESS_HALF_LIFE_DAYS` | 0.8 / 1.0 (1.0 = off) | 024 |
| `NEWS_REQUEST_TIMEOUT_S` | 2.0 | 009 |

Invalid combinations fail at startup, for example concurrency 0, rerank depth greater than retrieve depth, or a timeout below the rerank budget.

## Project layout

```
src/newssearch/
  ingest/    source.py (DuckDB selection) · clean.py · dedup.py · pipeline.py
  index/     bm25.py (bm25s + corpus checksum) · docstore.py
  retrieve/  base.py (Retriever interface) · bm25.py · temporal.py (intent router)
  rerank/    base.py (Reranker interface) · flashrank.py · freshness.py
  api/       app.py (FastAPI) · service.py (pipeline + admission control) · schemas.py · snippet.py
  eval/      querygen*.py · judge.py · systems.py · score.py · metrics.py · temporal_eval.py
             llm.py + llm_cache.py (structured, cached, budgeted) · review.py · judge_check*.py
             bench_*.py · loadtest.py · export_artifacts.py
tests/       unit/ · e2e/ (fixture -> ingest -> index -> API) · smoke/ (eval quality floor)
config/      frozen.env          eval_artifacts/   shareable eval data (no article text)
```

## Engineering

- **Tests:** 129 tests across unit, E2E and smoke.
  - **Unit:** pure logic (dedup, cleaning, metrics, router, freshness blend, query rules), the LLM cache and cost guard, admission control, and config regression.
  - **E2E:** fixture → ingest → index → API.
  - **Smoke:** a deterministic eval with a quality floor.
- **CI (GitHub Actions), on every push:**
  - lint (ruff) and strict type checking (mypy);
  - tests with a **coverage gate of ≥ 95%** on the serving and core-logic modules (currently 98%);
  - the eval smoke test;
  - a Docker build that runs the E2E test inside the image with `--network none`;
  - the runtime image is tagged with the git SHA and checked to run as non-root.
  - CI makes no paid API calls.
- **Docker:** one image, with dependencies pinned by `uv.lock`, the reranker model baked in at build time, and a non-root user. Compose runs the API plus a one-shot ingest job on a shared volume. Ingest is deterministic: the corpus built in the container has the same checksum as the frozen one.

## Known limitations / next steps

- **RRF:** fusing BM25 with a dense retriever (`bge-small`, k ∈ {10, 30, 60, 100}) is deferred (ADR-003).
- **Freshness evaluation** (ADR-024):
  - **Partly circular.** The time-aware judge's rubric rewards recency (2 = relevant *and* the latest state), so a recency boost scoring well on it is partly built in. The +0.039 test gain shows the blend matches a freshness-aware definition of relevance, not that users prefer it. Fresh@10 is judge-free but measures what the blend optimises. nDCG rose rather than fell, which suggests relevance was kept.
  - **Dev barely separates half-lives.** Dev queries have as_of = Mar 3 and the corpus starts Mar 2, so dev articles are only 0–1 days old, while test allows up to 4.
  - **Small samples.** 20 queries per temporal split, and 6 blend configs tried on dev, so the dev numbers are optimistic.
  - **Hand-picked parts.** The grid values (α ∈ {0.8, 0.6, 0.4}, half-life ∈ {1, 2} days) are judgement calls, and relevance is min-max scaled per query, so α is relative within each query. The router's term list was adjusted on false positives in the 140 non-temporal queries. "Developing story" is defined lexically (≥ 2 earlier articles close on BM25 of the title).
  - **Topic concentration.** About 7 of the 20 dev temporal queries are about the Iran–Israel war.
  - **Coarse signal.** `publish_date` has day granularity, and the keyword router misses implicit temporal intent (e.g. "Iran ceasefire talks").
  - **Next steps:** a larger temporal slice spread over more days, human labels for the time-aware judge, and tuning the half-life on data with a wider age spread.
- **Judge quality:** on 30 human-labelled pairs, the blind result is 77% binary agreement and quadratic kappa 0.55 [0.28, 0.76]. After the human reconciled their own labelling errors (not blind) it is 93% and 0.84. The remaining disagreements are the judge being stricter, at the level of the specific aspect rather than the topic (ADR-022).
- **Reranker capacity:** about 3.5 reranks/s on 16 vCPU. Above that, traffic gets BM25 quality (flagged `reranked: false`).
- **Near-duplicates:** detection is deferred. Syndicated variants still crowd the top 10.
- **Scope:** English only, 5 days of news, and no authentication or rate limiting on the API.
