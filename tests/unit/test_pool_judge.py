import pytest

from newssearch.eval.judge import Grade, JudgeError, Judgments, groups, shuffled, validate
from newssearch.eval.systems import build_pool


def test_pool_union_top_depth_plus_source() -> None:
    runs = {"a": {"q1": ["d1", "d2", "d3"]}, "b": {"q1": ["d3", "d4", "d5"]}}
    assert build_pool(runs, {"q1": "src"}, depth=2) == {"q1": ["d1", "d2", "d3", "d4", "src"]}


def test_shuffle_deterministic_and_order_independent() -> None:
    docs = [f"d{i}" for i in range(12)]
    assert shuffled("q1", docs) == shuffled("q1", list(reversed(docs)))
    assert sorted(shuffled("q1", docs)) == sorted(docs)


def test_groups_split() -> None:
    assert [len(g) for g in groups([str(i) for i in range(23)], 10)] == [10, 10, 3]


def test_validate_requires_exactly_one_grade_per_article() -> None:
    ok = Judgments(grades=[Grade(article_id=i, grade=1, reason="r") for i in (2, 1)])
    assert set(validate(ok, 2)) == {1, 2}
    with pytest.raises(JudgeError):
        validate(Judgments(grades=[Grade(article_id=1, grade=2, reason="r")]), 2)
    dup = Judgments(grades=[Grade(article_id=1, grade=2, reason="r")] * 2)
    with pytest.raises(JudgeError):
        validate(dup, 2)
