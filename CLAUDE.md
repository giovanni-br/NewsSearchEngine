# Project
take-home for Linkup(search API for AI agents), for an applied scientist/ Machine Learning Engineer.
we need to build a news search engine: a user or an agent searches anything and gets relevant news articles back, ranked.

We have arround 4h maximum for that.I must explain and defend every choice, and this transcript is shared with the reviewers.

# Working Rules
- For consequential choices, give your recommendation and main trade-off, then wait for my decision. Proceed with routine or reversible work.
- Flag important uncertainty or conflicting evidence.
- simplest version first
- rune on dev only. Write settings to config before scoring test.
- Report quality with 95% CIs, plus latency and cost per query.
- no leakage: query-time decisions use only query-time information; eval generation never sees test labels.
- LLM calls: structured output, cached, cost guard.
- Log decisions as lightweight ADRs in DECISIONS.md: proposed / decided / why / result.
- If a result looks wrong, stop and tell me.

# Infra/Engineering
-modules with clear boundaries: ingest, index, retrieve, rerank, api, eval. retrievers and rerankers share one interface so they can be swapped by config.
- tests come with the code: unit tests for the pure logic (dedup, metrics, router) + one end-to-end test (small fixture, ingest, index, search).
- CI runs a small deterministic eval smoke fixture to catch functional regressions; it does not require identical top-10 rankings. Ranking-quality comparisons run on the frozen dev set using predeclared metrics.
- CI on every push (GitHub Actions): lint, type check, tests, eval smoke test, docker build. no paid API calls in CI
- Must run with docker compose: one image (pinned deps, models baked in at build, non-root), an API service, and ingestion as a one-shot job sharing the index volume. CI builds the image and runs the e2e test inside it.
- API: typed request/response schemas, /v1/search, /health, timeouts.
- Stretch goals after retrieval and evaluation are valid: git-SHA image tags, versioned indexes, atomic index swaps, and rollback.
- config and API keys only from env vars, never in the repo.
