from newssearch.api.snippet import make_snippet

TEXT = (
    "The mayor opened the new library on Monday. Officials praised the design. "
    "The earthquake damaged three bridges in the north. Repairs will take months."
)


def test_picks_sentence_with_query_terms() -> None:
    assert make_snippet("earthquake bridges", TEXT).startswith("The earthquake damaged")


def test_tie_falls_back_to_lead() -> None:
    assert make_snippet("zzz", TEXT).startswith("The mayor opened")


def test_respects_max_chars_and_marks_truncation() -> None:
    s = make_snippet("word", "word " * 200, max_chars=50)
    assert len(s) <= 50 and s.endswith("…")


def test_empty_text() -> None:
    assert make_snippet("q", "   ") == ""
