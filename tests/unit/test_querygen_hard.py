from newssearch.eval.querygen_hard import hard_violations

TITLE = "Tottenham sack Igor Tudor after defeat to Arsenal"


def test_name_light_rule() -> None:
    assert hard_violations("Why did Tottenham fire Igor Tudor so quickly?", "why", TITLE)
    assert (
        hard_violations("Why did a London club dismiss its coach so quickly?", "why", TITLE) == []
    )


def test_headline_overlap_stricter() -> None:
    assert hard_violations("why sack after defeat to rivals", "why", TITLE)


def test_type_forms() -> None:
    assert hard_violations("How did a London club dismiss its coach?", "why", TITLE)
    assert hard_violations("What will a coaching change do for fans?", "impact", TITLE)
    ok = "What impact will the coaching change have on the club's season?"
    assert hard_violations(ok, "impact", TITLE) == []


def test_inherits_date_rule() -> None:
    assert hard_violations("Why did a London club change coaches in March?", "why", TITLE)
