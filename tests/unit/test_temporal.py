import pytest

from newssearch.rerank.freshness import FreshnessConfig, blend, freshness
from newssearch.retrieve.base import Hit
from newssearch.retrieve.temporal import has_temporal_intent, temporal_terms


@pytest.mark.parametrize(
    "q",
    [
        "latest on the Iran talks",
        "What happened today in Gaza?",
        "Recent oil price moves",
        "breaking: earthquake Japan",
        "Fed rate decision update",
        "this week in AI",
    ],
)
def test_router_fires_on_temporal_terms(q: str) -> None:
    assert has_temporal_intent(q)


@pytest.mark.parametrize(
    "q",
    [
        "Why did the Taliban legalize domestic violence?",
        "Kuminga Hawks trade Warriors",
        "Newcastle United transfer",
        "renewable energy subsidies",
        "Justin Bieber concert",
        "New York cash payment program",
        "Taliban new penal code",
    ],
)
def test_router_ignores_non_temporal(q: str) -> None:
    assert not has_temporal_intent(q)  # word boundaries: "Newcastle", "renewable", "Justin"


def test_terms_listed_once_each_match() -> None:
    assert temporal_terms("latest update this week") == ["latest", "update", "this week"]


def test_freshness_halves_per_half_life() -> None:
    assert freshness(0, 1) == 1.0
    assert freshness(1, 1) == pytest.approx(0.5)
    assert freshness(2, 2) == pytest.approx(0.5)
    assert freshness(-3, 1) == 1.0  # future-dated input is clamped, never boosted


HITS = [Hit("old_rel", 10.0), Hit("new_mid", 6.0), Hit("new_low", 1.0)]
DAYS = [100, 103, 103]  # query day 103


def test_alpha_one_is_relevance_only() -> None:
    assert blend(HITS, DAYS, 103, FreshnessConfig(alpha=1.0)) == HITS


def test_freshness_promotes_recent_relevant_docs() -> None:
    out = blend(HITS, DAYS, 103, FreshnessConfig(alpha=0.5, half_life_days=1))
    # old_rel: .5*1 + .5*.125 = .5625 ; new_mid: .5*.556 + .5*1 = .778 ; new_low: .5
    assert [h.doc_id for h in out] == ["new_mid", "old_rel", "new_low"]


def test_equal_scores_and_ties_are_stable() -> None:
    hits = [Hit("a", 1.0), Hit("b", 1.0)]
    assert [h.doc_id for h in blend(hits, [5, 5], 5, FreshnessConfig(alpha=0.5))] == ["a", "b"]


def test_temporal_query_rules() -> None:
    from newssearch.eval.querygen_temporal import temporal_violations

    title = "Oil prices spike as war in Iran strains global supply"
    assert temporal_violations("latest crude benchmark moves amid gulf conflict", title) == []
    assert temporal_violations(
        "crude benchmark moves amid gulf conflict", title
    )  # no temporal word
    assert temporal_violations("latest crude benchmark moves in March", title)  # date
    long_q = "latest news on " + " ".join(["crude"] * 12)
    assert temporal_violations(long_q, title)
