import pytest

from newssearch.eval.judge_check import quadratic_kappa


def test_kappa_perfect_and_chance() -> None:
    assert quadratic_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    assert quadratic_kappa([0, 2, 0, 2], [2, 0, 2, 0]) < 0


def test_kappa_partial() -> None:
    k = quadratic_kappa([2, 2, 1, 0, 0], [2, 1, 1, 0, 1])
    assert 0 < k < 1
