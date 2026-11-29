from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from newssearch.eval.llm import LLMClient
from newssearch.eval.llm_cache import BudgetExceededError, CostGuard, LLMCache, Price
from newssearch.eval.querygen import too_close_to_title, violations


def test_title_copy_rejected() -> None:
    title = "Bam Adebayo scores 83 points in Heat win over Wizards"
    assert too_close_to_title("Adebayo scores 83 points", title)  # substring
    assert too_close_to_title("Bam Adebayo scores 83 points Heat Wizards", title)
    assert not too_close_to_title("highest NBA scoring games this season", title)
    assert too_close_to_title("", title)


class Out(BaseModel):
    answer: str


class FakeUsage:
    input_tokens = 100
    output_tokens = 10


class FakeResp:
    stop_reason = "end_turn"
    usage = FakeUsage()
    _request_id = "req_test"

    def __init__(self) -> None:
        self.parsed_output = Out(answer="ok")


class FakeMessages:
    def __init__(self) -> None:
        self.n = 0

    def parse(self, **kw: Any) -> FakeResp:
        self.n += 1
        return FakeResp()


class FakeClient:
    def __init__(self) -> None:
        self.messages = FakeMessages()


def _llm(tmp_path: Path, budget: float = 1.0) -> tuple[LLMClient, FakeClient]:
    fake = FakeClient()
    guard = CostGuard(budget, {"m": Price(1.0, 5.0)})
    return LLMClient(LLMCache(tmp_path / "c.sqlite"), guard, fake), fake  # type: ignore[arg-type]


def test_second_identical_call_is_cached_and_free(tmp_path: Path) -> None:
    llm, fake = _llm(tmp_path)

    def call() -> Out:
        return llm.structured(
            model="m", prompt_version="v1", system="s", user="u", schema=Out, max_tokens=50
        )

    assert call().answer == "ok"
    spent = llm.guard.spent_usd
    assert call().answer == "ok"
    assert fake.messages.n == 1 and llm.hits == 1 and llm.guard.spent_usd == spent


def test_budget_blocks_before_calling_api(tmp_path: Path) -> None:
    llm, fake = _llm(tmp_path, budget=1e-9)
    with pytest.raises(BudgetExceededError):
        llm.structured(
            model="m", prompt_version="v1", system="s", user="u", schema=Out, max_tokens=50
        )
    assert fake.messages.n == 0


TITLE = "Oil prices spike as war in Iran strains global supply"


def test_violations_keyword_length() -> None:
    assert violations("oil", "keyword", TITLE)
    assert violations("crude benchmark jump amid gulf conflict fears", "keyword", TITLE)
    assert violations("crude benchmark jump gulf", "keyword", TITLE) == []
    assert (
        violations("why are crude benchmarks jumping amid the gulf conflict", "question", TITLE)
        == []
    )


def test_violations_dates() -> None:
    for q in [
        "sneaker releases March",
        "sneaker releases 2026",
        "sneaker drop 3/5",
        "sneaker drop 2026-03-05",
        "sneaker drop on the 5th",
        "sneaker releases sept",
    ]:
        assert violations(q, "event", TITLE), q
    assert violations("sneaker releases this weekend", "event", TITLE) == []


def test_violations_headline_copy() -> None:
    assert violations("oil prices spike Iran war", "keyword", TITLE)
    assert violations("Iran oil prices", "keyword", TITLE) == []  # short entity query ok
