# News Search Engine

A user or an AI agent sends a query and gets back ranked news articles with snippets. The pipeline is BM25 retrieval, a cross-encoder reranker, and a freshness blend for time-sensitive queries. The corpus is Infini-News, English articles published 2026-03-02 to 2026-03-06 (275,723 after cleaning and dedup).

Every design decision, with its trade-off and result, is in [DECISIONS.md](DECISIONS.md).

## Results

These are test results, scored once with the config frozen beforehand. Values are nDCG@10 with 95% bootstrap CIs.

| slice | BM25 | BM25 + FlashRank | paired Δ |
|---|---|---|---|
| light, n = 50 | 0.897 [0.852, 0.935] | 0.950 [0.931, 0.968] | +0.053 [+0.022, +0.090] |
| hard, n = 20 | 0.686 [0.553, 0.804] | 0.759 [0.612, 0.879] | +0.073 [−0.075, +0.197] |
| **combined, n = 70** | 0.837 [0.782, 0.886] | 0.896 [0.847, 0.935] | **+0.059 [+0.011, +0.103]** |

- **Freshness** (temporal slice, n = 20): the blend raises nDCG@10 from 0.888 to 0.927, a difference of **+0.039 [+0.003, +0.077]**. Fresh@10 goes from 0.40 to 0.54.
- **Latency:** BM25 alone takes 5.5 ms p50. With the reranker it takes 308 ms p50 and 378 ms p95 on 16 vCPU.
- **Load:** 0% timeouts at concurrency 8, because overloaded requests fall back to BM25 (flagged `reranked: false`).

| concurrency | p50 | p95 | throughput | reranked |
|---|---|---|---|---|
| 1 | 308 ms | 378 ms | 3.2 rps | 100% |
| 4 | 353 ms | 817 ms | 7.3 rps | 50% |
| 8 | 335 ms | 826 ms | 18.0 rps | 20% |

## Architecture

```mermaid
flowchart LR
    subgraph job["ingest job · one-shot"]
        direction TB
        HF[("Infini-News on HF<br/>parquet, pinned revision")] --> SEL["DuckDB selection<br/>English · Mar 2–6 · crawl lag ≤ 3 d"]
        SEL --> CLEAN["clean<br/>short · bot-wall · template pages"]
        CLEAN --> DEDUP["exact dedup<br/>SHA-256 of normalized body"]
        DEDUP --> IDX["bm25s index<br/>title ×2 + body, stemmed"]
    end

    VOL[("news-data volume<br/>corpus + index + checksum")]
    DEDUP --> VOL
    IDX --> VOL

    subgraph api["api service · FastAPI"]
        direction TB
        EP["POST /v1/search<br/>GET /health"] --> PIPE["retrieve → rerank → freshness → snippets"]
    end

    VOL -- "read-only; refuses a<br/>mismatched index" --> api
    CLIENT(["user / AI agent"]) <--> EP
```

### Query flow

```mermaid
flowchart TD
    Q["request<br/>query · k · dates · as_of"] --> CLAMP["no article after as_of"]
    CLAMP --> BM25["BM25 top-100"]
    BM25 --> SLOT{"rerank slot free<br/>and time left?"}
    SLOT -- yes --> RR["FlashRank rerank top-20"]
    SLOT -- no --> FB["keep BM25 order<br/>reranked = false"]
    RR --> ROUTER{"temporal intent?"}
    FB --> ROUTER
    ROUTER -- yes --> BLEND["0.8·relevance + 0.2·freshness"]
    ROUTER -- no --> OUT
    BLEND --> OUT["top-k + snippets"]
```

## Evaluation

```mermaid
flowchart LR
    SRC["source articles<br/>dev Mar 2–3 · test Mar 5–6"] --> GEN["query generation<br/>Haiku 4.5, rules in code"]
    GEN --> RUN["run systems"]
    RUN --> POOL["pool = system tops ∪ source"]
    POOL --> JUDGE["LLM judge · Opus 4.6<br/>2/1/0, blind, cached, budgeted"]
    JUDGE --> MET["nDCG@10 · bootstrap CIs"]
    MET --> DEV{"choose on dev"}
    DEV --> FREEZE["config/frozen.env"]
    FREEZE --> TEST["score test once"]
```

- **Slices:**
  - **light** (50 + 50): question / keyword / entity / event;
  - **hard** (20 + 20): paraphrase / why / impact;
  - **temporal** (20 + 20): latest / recent / now, each with a query time.
- **No leakage:** query generation only sees the source article, retrieval never returns articles published after the query time, and test runs refuse to start without the frozen config.
- **Judge check:** on 30 blind human labels, agreement is 77% and kappa 0.55.
- **Artifacts:** queries, qrels, runs and reports are in [`eval_artifacts/`](eval_artifacts), with no article text.

## Run

```bash
docker compose build
docker compose run --rm ingest     # build corpus + index on the shared volume
docker compose up -d api           # http://localhost:8000

curl -s localhost:8000/v1/search -H 'content-type: application/json' \
     -d '{"query": "latest Iran war oil prices", "k": 3, "as_of": "2026-03-05"}'
```

- **Request:** `query` (required), `k` (1–50, default 10), and optionally `date_from` / `date_to` and `as_of` (the query time).
- **Response:** ranked results (title, url, source, date, snippet), plus `reranked` and `freshness_applied` flags.
- **Health:** `GET /health` reports version, git SHA and index info.

## Limitations

- **Freshness eval is partly circular.** The time-aware judge rewards recency, so the gain shows agreement with a freshness-aware definition of relevance, not user preference. The settings were tuned on 20 dev queries where articles were only 0–1 days old.
- **Judge is stricter than the human,** grading the specific aspect asked about rather than the topic (blind kappa 0.55).
- **Reranker capacity is about 3.5 reranks/s.** Above that, traffic gets BM25 quality.
- **Not yet done:** near-duplicate detection, dense retrieval with RRF, English beyond 5 days of news, authentication and rate limiting.
