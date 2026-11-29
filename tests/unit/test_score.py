from newssearch.eval.score import score


def _run(rankings: dict[str, list[str]]) -> dict[str, object]:
    return {"rankings": rankings, "latency_ms": {q: 1.0 for q in rankings}}


def test_score_paired_comparison_and_types() -> None:
    qrels = {f"q{i}": {"good": 2, "bad": 0} for i in range(20)}
    runs = {
        "base": _run({q: ["bad", "good"] for q in qrels}),
        "better": _run({q: ["good", "bad"] for q in qrels}),
    }
    types = {q: ("keyword" if i % 2 else "question") for i, q in enumerate(qrels)}
    r = score(runs, qrels, types, baseline="base")
    assert r["systems"]["better"]["ndcg@10"]["mean"] == 1.0
    cmp = r["vs_baseline"]["better"]
    assert cmp["significant"] and cmp["wins"] == 20 and cmp["losses"] == 0
    assert set(r["systems"]["base"]["ndcg@10_by_type"]) == {"keyword", "question"}
    assert r["systems"]["base"]["judged@10"]["mean"] == 2 / 10
