import math

import pytest

from newssearch.eval.metrics import (
    bootstrap_ci,
    judged_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    per_query,
    recall_at_k,
)

J = {"a": 2, "b": 1, "c": 0}


def test_ndcg_perfect_and_worst() -> None:
    assert ndcg_at_k(["a", "b", "c"], J, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], J, 10) == 0.0


def test_ndcg_hand_computed() -> None:
    # ranking b, a: dcg = 1/log2(2) + 2/log2(3); ideal = 2 + 1/log2(3)
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], J, 10) == pytest.approx(expected)


def test_ndcg_cutoff_applies_to_ideal() -> None:
    assert ndcg_at_k(["a"], J, 1) == pytest.approx(1.0)


def test_ndcg_no_relevant() -> None:
    assert ndcg_at_k(["a"], {"a": 0}, 10) == 0.0


def test_recall_mrr_judged() -> None:
    assert recall_at_k(["x", "b"], J, 10) == 0.5
    assert mrr_at_k(["x", "c", "b"], J, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x"], J, 10) == 0.0
    assert judged_at_k(["a", "x", "c", "y"], J, 4) == 0.5
    assert judged_at_k(["a"], J, 10) == 0.1


def test_per_query_missing_run_scores_zero() -> None:
    qrels = {"q1": {"a": 2}, "q2": {"b": 1}}
    assert per_query({"q1": ["a"]}, qrels, "ndcg", 10) == {"q1": 1.0, "q2": 0.0}


def test_bootstrap_deterministic_and_brackets_mean() -> None:
    vals = [0.1, 0.4, 0.5, 0.9, 0.3]
    e1, e2 = bootstrap_ci(vals, n_resamples=2000), bootstrap_ci(vals, n_resamples=2000)
    assert e1 == e2
    assert e1.lo <= e1.mean <= e1.hi
    assert bootstrap_ci([0.5] * 5, n_resamples=100).lo == 0.5


def test_paired_bootstrap_detects_consistent_gain() -> None:
    a = {f"q{i}": 0.3 for i in range(30)}
    b = {f"q{i}": 0.3 + 0.1 + (i % 3) * 0.01 for i in range(30)}
    est = paired_bootstrap(a, b, n_resamples=2000)
    assert est.lo > 0
    with pytest.raises(ValueError):
        paired_bootstrap(a, {"q0": 1.0})
