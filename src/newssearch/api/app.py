"""FastAPI app: /v1/search, /health. Loads corpus + index once at startup and refuses
to start if the index was built from a different corpus."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from newssearch.api.schemas import Health, SearchRequest, SearchResponse
from newssearch.api.service import MIN_RERANK_BUDGET_S, SearchService, ServiceConfig
from newssearch.index.bm25 import BM25Index, file_sha256
from newssearch.index.docstore import DocStore
from newssearch.rerank.base import IdentityReranker, Reranker
from newssearch.rerank.freshness import FreshnessConfig
from newssearch.retrieve.bm25 import BM25Retriever


@dataclass(frozen=True, slots=True)
class ApiSettings:
    data_dir: Path = Path("data")
    retrieve_depth: int = 100
    rerank_depth: int = 20
    timeout_s: float = 2.0
    reranker: str = "none"  # none | flashrank
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    model_dir: Path = Path("models")
    rerank_max_length: int = 256  # ADR-013
    rerank_concurrency: int = 2  # ADR-020
    rerank_queue_wait_s: float = 0.3
    freshness_alpha: float = 1.0  # 1.0 = off; tuned on temporal dev (ADR-024)
    freshness_half_life_days: float = 1.0

    @classmethod
    def from_env(cls) -> ApiSettings:
        d = cls()
        env = os.environ.get
        return cls(
            data_dir=Path(env("NEWS_DATA_DIR", str(d.data_dir))),
            retrieve_depth=int(env("NEWS_RETRIEVE_DEPTH", str(d.retrieve_depth))),
            rerank_depth=int(env("NEWS_RERANK_DEPTH", str(d.rerank_depth))),
            timeout_s=float(env("NEWS_REQUEST_TIMEOUT_S", str(d.timeout_s))),
            reranker=env("NEWS_RERANKER", d.reranker),
            rerank_model=env("NEWS_RERANK_MODEL", d.rerank_model),
            model_dir=Path(env("NEWS_MODEL_DIR", str(d.model_dir))),
            rerank_max_length=int(env("NEWS_RERANK_MAX_LENGTH", str(d.rerank_max_length))),
            rerank_concurrency=int(env("NEWS_RERANK_CONCURRENCY", str(d.rerank_concurrency))),
            freshness_alpha=float(env("NEWS_FRESHNESS_ALPHA", str(d.freshness_alpha))),
            freshness_half_life_days=float(
                env("NEWS_FRESHNESS_HALF_LIFE_DAYS", str(d.freshness_half_life_days))
            ),
            rerank_queue_wait_s=float(env("NEWS_RERANK_QUEUE_WAIT_S", str(d.rerank_queue_wait_s))),
        )


def build_reranker(s: ApiSettings) -> Reranker:
    if s.reranker == "none":
        return IdentityReranker()
    if s.reranker == "flashrank":
        from newssearch.rerank.flashrank import FlashRankReranker

        threads = max(1, (os.cpu_count() or 2) // s.rerank_concurrency)
        return FlashRankReranker(
            s.rerank_model, s.model_dir, s.rerank_max_length, intra_op_threads=threads
        )
    raise ValueError(f"unknown reranker {s.reranker!r}")


API_VERSION = "0.2.0"


def service_config(s: ApiSettings) -> ServiceConfig:
    """Settings -> pipeline config (pure; regression-tested against config/frozen.env)."""
    if s.timeout_s <= 0:
        raise ValueError("NEWS_REQUEST_TIMEOUT_S must be > 0")
    if s.reranker != "none" and s.timeout_s <= MIN_RERANK_BUDGET_S:
        raise ValueError(
            f"timeout {s.timeout_s}s <= min rerank budget {MIN_RERANK_BUDGET_S}s: "
            "the reranker would never run"
        )
    return ServiceConfig(
        s.retrieve_depth,
        s.rerank_depth,
        rerank_concurrency=s.rerank_concurrency,
        rerank_queue_wait_s=s.rerank_queue_wait_s,
        freshness=FreshnessConfig(s.freshness_alpha, s.freshness_half_life_days),
    )


def build_service(s: ApiSettings) -> SearchService:
    corpus = s.data_dir / "corpus" / "articles.parquet"
    sha = file_sha256(corpus)
    index = BM25Index.load(s.data_dir / "index" / "bm25", expected_corpus_sha256=sha)
    return SearchService(
        retriever=BM25Retriever(index),
        reranker=build_reranker(s),
        store=DocStore(corpus),
        cfg=service_config(s),
        corpus_sha256=sha,
    )


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = build_service(settings)
        yield

    app = FastAPI(title="News Search", version=API_VERSION, lifespan=lifespan)

    def _service(request: Request) -> SearchService:
        svc: SearchService = request.app.state.service
        return svc

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        svc = _service(request)
        index = svc.retriever.index if isinstance(svc.retriever, BM25Retriever) else None
        return Health(
            status="ok",
            version=API_VERSION,
            git_sha=os.environ.get("GIT_SHA", "unknown"),
            docs=len(svc.store),
            corpus_sha256=svc.corpus_sha256,
            retriever=svc.retriever.name,
            reranker=svc.reranker.name,
            bm25=asdict(index.cfg) if index else {},
        )

    @app.post("/v1/search", response_model=SearchResponse)
    async def search(req: SearchRequest, request: Request) -> SearchResponse:
        svc = _service(request)
        try:
            # The worker thread is not cancelled on timeout; the client gets a 504
            # and the thread finishes in the background.
            deadline = time.monotonic() + settings.timeout_s
            return await asyncio.wait_for(
                run_in_threadpool(svc.search, req, deadline), timeout=settings.timeout_s
            )
        except TimeoutError as e:
            raise HTTPException(status_code=504, detail="search timed out") from e

    return app
