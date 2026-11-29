from datetime import UTC, datetime

from newssearch.ingest.dedup import Article, content_hash, dedup_exact, normalize


def _a(doc_id: str, title: str, body: str, day: int | None = 2) -> Article:
    ts = datetime(2026, 3, day, tzinfo=UTC) if day is not None else None
    return Article(doc_id=doc_id, title=title, body=body, published_at=ts)


def test_normalize_whitespace_case_unicode() -> None:
    assert normalize("  Hello\n\tWORLD  ") == "hello world"
    # NFKC folds the full-width "Ａ" and the non-breaking space.
    assert normalize("Ａ b") == "a b"


def test_trivial_variants_hash_equal() -> None:
    assert content_hash(_a("1", "Title", "Body  text")) == content_hash(
        _a("2", " title ", "body\ntext")
    )


def test_title_body_boundary_matters() -> None:
    # Short bodies hash title + body; the separator keeps the boundary.
    assert content_hash(_a("1", "a", "b c")) != content_hash(_a("2", "a b", "c"))


def test_different_content_kept() -> None:
    result = dedup_exact([_a("1", "T", "x"), _a("2", "T", "y")])
    assert [a.doc_id for a in result.kept] == ["1", "2"]
    assert result.n_removed == 0


def test_earliest_published_is_representative() -> None:
    result = dedup_exact([_a("late", "T", "B", day=5), _a("early", "T", "B", day=3)])
    assert [a.doc_id for a in result.kept] == ["early"]
    assert result.duplicate_of == {"late": "early"}


def test_tie_broken_by_doc_id_and_undated_last() -> None:
    result = dedup_exact([_a("b", "T", "B"), _a("a", "T", "B"), _a("0", "T", "B", day=None)])
    assert [a.doc_id for a in result.kept] == ["a"]
    assert result.duplicate_of == {"b": "a", "0": "a"}


def test_deterministic_under_input_permutation() -> None:
    docs = [_a("x", "T", "B", day=4), _a("y", "T", "B", day=2), _a("z", "U", "B")]
    r1 = dedup_exact(docs)
    r2 = dedup_exact(list(reversed(docs)))
    assert {a.doc_id for a in r1.kept} == {a.doc_id for a in r2.kept} == {"y", "z"}
    assert r1.duplicate_of == r2.duplicate_of == {"x": "y"}


def test_empty_input() -> None:
    result = dedup_exact([])
    assert result.kept == [] and result.duplicate_of == {}


LONG = "wire story body " * 40  # 640 chars, above the default threshold


def test_substantial_body_ignores_title() -> None:
    result = dedup_exact([_a("1", "Headline A", LONG), _a("2", "Other headline", LONG)])
    assert result.duplicate_of == {"2": "1"}


def test_short_body_still_uses_title() -> None:
    result = dedup_exact([_a("1", "Headline A", "Read more."), _a("2", "Headline B", "Read more.")])
    assert result.n_removed == 0


def test_threshold_is_configurable() -> None:
    docs = [_a("1", "A", "same short body"), _a("2", "B", "same short body")]
    assert dedup_exact(docs, min_body_chars=5).n_removed == 1
    assert dedup_exact(docs, min_body_chars=500).n_removed == 0
