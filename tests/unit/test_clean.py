from newssearch.ingest.clean import junk_reason, template_body_ids

LONG = "The council voted on Tuesday to approve the new budget. " * 10  # ~560 chars


def _reason(title: str, body: str) -> str | None:
    return junk_reason(title, body, min_chars=300, boilerplate_max_chars=1000)


def test_short_body_dropped() -> None:
    assert _reason("Title", "Too short.") == "too_short"


def test_length_counts_normalized_chars() -> None:
    assert _reason("T", "x" + " " * 400) == "too_short"


def test_real_article_kept() -> None:
    assert _reason("Budget approved", LONG) is None


def test_bot_wall_in_short_body_dropped() -> None:
    body = "Please confirm that you are NOT A ROBOT to continue. " + "filler text " * 30
    assert _reason("Notice", body) == "boilerplate"


def test_boilerplate_in_title_counts() -> None:
    assert _reason("Browser check...", LONG) == "boilerplate"


def test_phrase_in_long_body_kept() -> None:
    body = LONG * 2 + " The site returned a page not found error for some users."
    assert len(body) >= 1000
    assert _reason("Outage", body) is None


def test_template_body_same_host_many_titles_dropped() -> None:
    chrome = "Skip to main content Menu Subscribe Login " * 20
    rows = [(f"t{i}", "site.test", f"Different story {i}", chrome) for i in range(3)]
    assert template_body_ids(rows) == {"t0", "t1", "t2"}


def test_syndication_across_hosts_not_dropped() -> None:
    rows = [(f"s{i}", f"host{i}.test", f"Headline variant {i}", LONG) for i in range(5)]
    assert template_body_ids(rows) == set()


def test_same_host_two_titles_below_threshold_kept() -> None:
    rows = [("a", "h.test", "Title A", LONG), ("b", "h.test", "Title B", LONG)]
    assert template_body_ids(rows) == set()
    assert template_body_ids(rows, min_titles=2) == {"a", "b"}


def test_title_variants_by_case_count_once() -> None:
    rows = [(f"c{i}", "h.test", t, LONG) for i, t in enumerate(["News", "NEWS ", "news", "Other"])]
    assert template_body_ids(rows) == set()
