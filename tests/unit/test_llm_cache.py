from pathlib import Path

import pytest

from newssearch.eval.llm_cache import (
    BudgetExceededError,
    CostGuard,
    LLMCache,
    Price,
    cache_key,
)

REQ = {"model": "m", "prompt_version": "v1", "messages": [{"role": "user", "content": "hi"}]}


def test_cache_key_is_order_independent_and_sensitive() -> None:
    reordered = {"messages": REQ["messages"], "prompt_version": "v1", "model": "m"}
    assert cache_key(REQ) == cache_key(reordered)
    assert cache_key(REQ) != cache_key({**REQ, "prompt_version": "v2"})


def test_cache_roundtrip_and_persistence(tmp_path: Path) -> None:
    db = tmp_path / "llm.sqlite"
    c = LLMCache(db)
    assert c.get(REQ) is None
    c.put(REQ, {"queries": ["a"]}, input_tokens=10, output_tokens=5, cost_usd=0.01)
    assert LLMCache(db).get(REQ) == {"queries": ["a"]}  # survives reopen
    assert LLMCache(db).total_cost_usd() == pytest.approx(0.01)


def test_cost_guard_refuses_over_budget() -> None:
    g = CostGuard(budget_usd=1.0, prices={"m": Price(input_per_mtok=1.0, output_per_mtok=5.0)})
    g.check("m", est_input_tokens=100_000, max_output_tokens=100_000)  # worst 0.6
    g.record("m", 100_000, 100_000)
    assert g.spent_usd == pytest.approx(0.6)
    with pytest.raises(BudgetExceededError):
        g.check("m", est_input_tokens=100_000, max_output_tokens=100_000)


def test_cost_guard_unknown_model_fails_loudly() -> None:
    with pytest.raises(KeyError):
        CostGuard(1.0, {}).check("other", 1, 1)
