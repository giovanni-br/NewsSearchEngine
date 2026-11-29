"""Regression tests for freshness (ADR-024): config validation, blend edge cases, the
temporal pool covering every blend config, judged@k edge cases, and the frozen config
actually enabling the blend in the API."""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest

from newssearch.api.app import ApiSettings, service_config
from newssearch.eval.metrics import judged_at_k
from newssearch.eval.temporal_eval import GRID, RERANK_DEPTH, temporal_pool
from newssearch.rerank.freshness import FreshnessConfig, blend
from newssearch.retrieve.base import Hit

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "config" / "frozen.env"


# ---- config validation
@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_alpha_out_of_range_rejected(alpha: float) -> None:
    with pytest.raises(ValueError):
        FreshnessConfig(alpha=alpha)


@pytest.mark.parametrize("half_life", [0.0, -1.0])
def test_non_positive_half_life_rejected(half_life: float) -> None:
    with pytest.raises(ValueError):
        FreshnessConfig(alpha=0.5, half_life_days=half_life)


# ---- blend edge cases
def test_empty_and_single_hit() -> None:
    cfg = FreshnessConfig(alpha=0.5)
    assert blend([], [], 10, cfg) == []
    assert [h.doc_id for h in blend([Hit("a", 3.0)], [9], 10, cfg)] == ["a"]


def test_alpha_zero_orders_by_freshness_only() -> None:
    hits = [Hit("old", 9.0), Hit("mid", 5.0), Hit("new", 1.0)]
    out = blend(hits, [7, 8, 10], 10, FreshnessConfig(alpha=0.0, half_life_days=1))
    assert [h.doc_id for h in out] == ["new", "mid", "old"]


def test_huge_half_life_keeps_relevance_order() -> None:
    hits = [Hit("a", 9.0), Hit("b", 5.0), Hit("c", 1.0)]
    out = blend(hits, [1, 9, 10], 10, FreshnessConfig(alpha=0.8, half_life_days=1e6))
    assert [h.doc_id for h in out] == ["a", "b", "c"]


def test_future_dated_doc_gets_no_extra_boost() -> None:
    # Future docs are filtered upstream; if one slips through it is treated as age 0.
    hits = [Hit("today", 5.0), Hit("future", 5.0)]
    out = blend(hits, [10, 12], 10, FreshnessConfig(alpha=0.5))
    assert [h.doc_id for h in out] == ["today", "future"]  # tie -> stable, no boost


def test_blend_only_reorders_never_adds_or_drops() -> None:
    rng = random.Random(0)
    hits = [Hit(f"d{i}", rng.random()) for i in range(20)]
    days = [rng.randint(0, 4) for _ in hits]
    for a, h in GRID:
        out = blend(hits, days, 4, FreshnessConfig(a, h))
        assert sorted(x.doc_id for x in out) == sorted(x.doc_id for x in hits)


# ---- pool completeness (the "judged@10 = 1 by construction" claim)
def test_temporal_pool_contains_every_blend_top10() -> None:
    rng = random.Random(1)
    bm25, reranked, sources, days = {}, {}, {}, {}
    for q in range(30):
        qid = f"q{q}"
        docs = [f"{qid}-d{i}" for i in range(100)]
        rng.shuffle(docs)
        bm25[qid] = docs
        head = docs[:RERANK_DEPTH]
        rng.shuffle(head)
        reranked[qid] = head + docs[RERANK_DEPTH:]
        sources[qid] = docs[rng.randrange(100)]
        days[qid] = {d: rng.randint(0, 4) for d in docs}
    pool = temporal_pool(bm25, reranked, sources)
    for qid in sources:
        assert set(bm25[qid][:10]) <= set(pool[qid]) and sources[qid] in pool[qid]
        head_hits = [Hit(d, float(-i)) for i, d in enumerate(reranked[qid][:RERANK_DEPTH])]
        for a, h in GRID:
            b = blend(head_hits, [days[qid][x.doc_id] for x in head_hits], 4, FreshnessConfig(a, h))
            assert {x.doc_id for x in b[:10]} <= set(pool[qid])


# ---- judged@k edge cases
def test_judged_at_k_edges() -> None:
    j = {"a": 2, "b": 0}
    assert judged_at_k(["a", "b"], j, 2) == 1.0
    assert judged_at_k(["a"], j, 10) == 0.1  # short ranking: unfilled slots count as unjudged
    assert judged_at_k([], j, 10) == 0.0
    assert judged_at_k(["a"], j, 0) == 0.0


# ---- frozen config -> API
def _frozen_env() -> dict[str, str]:
    out = {}
    for line in FROZEN.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k] = v
    return out


def test_frozen_config_enables_the_chosen_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in _frozen_env().items():
        monkeypatch.setenv(k, v)
    cfg = service_config(ApiSettings.from_env())
    assert cfg.freshness == FreshnessConfig(alpha=0.8, half_life_days=1.0)
    assert (cfg.rerank_depth, cfg.rerank_concurrency, cfg.rerank_queue_wait_s) == (20, 2, 0.3)


def test_default_config_has_blend_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEWS_FRESHNESS_ALPHA", raising=False)
    monkeypatch.delenv("NEWS_FRESHNESS_HALF_LIFE_DAYS", raising=False)
    assert service_config(ApiSettings.from_env()).freshness.alpha == 1.0


def test_every_frozen_key_is_read_by_the_code() -> None:
    # Catches typos in config/frozen.env that would silently fall back to defaults.
    src = "\n".join(p.read_text() for p in (ROOT / "src").rglob("*.py"))
    missing = [k for k in _frozen_env() if not re.search(rf'"{k}"', src)]
    assert missing == []
