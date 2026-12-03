import pytest

from application.rules import mentions, split_forbidden


@pytest.mark.parametrize(
    "clause",
    ["invariant min <= r", "invariant r >= min", "invariant forall k :: min <= a[k]", "invariant (min)"],
)
def test_whole_word_is_found(clause):
    assert mentions(clause, "min")


@pytest.mark.parametrize(
    "clause",
    ["invariant minimum <= r", "invariant a_min <= r", "invariant min2 == 1", "invariant xmin > 0",
     "invariant min' > 0", "invariant min? > 0"],
)
def test_longer_identifiers_are_not_matches(clause):
    assert not mentions(clause, "min")


def test_comments_are_ignored():
    assert not mentions("invariant 0 <= i // never use min here", "min")


def test_names_with_special_characters_are_escaped():
    assert mentions("invariant ok? == true", "ok?")
    assert not mentions("invariant okx == true", "ok?")


def test_split_keeps_clean_clauses_in_order_and_describes_rejections():
    kept, rejected = split_forbidden(
        ["invariant 0 <= i", "invariant min <= r && r <= max", "invariant r == a[0]"],
        ["min", "max", "unused"],
    )
    assert kept == ["invariant 0 <= i", "invariant r == a[0]"]
    assert rejected == ["invariant min <= r && r <= max  [mentions forbidden `min`, `max`]"]


def test_nothing_is_rejected_without_forbidden_names():
    assert split_forbidden(["invariant x"], []) == (["invariant x"], [])


@pytest.mark.parametrize(
    "clause",
    ["invariant a[..i].min() == r", "invariant s.min <= r", "invariant 0 <= i && a[..i].min() == r",
     "invariant x . min == 1"],
)
def test_member_access_is_not_the_variable(clause):
    assert not mentions(clause, "min")


def test_the_variable_next_to_a_member_access_is_still_found():
    assert mentions("invariant min.length == 1", "min")
    assert mentions("invariant a[..i].min() == min", "min")
    assert mentions("invariant s.min <= min", "min")


def test_the_reported_false_positive_is_kept():
    kept, rejected = split_forbidden(
        ["invariant 0 <= i <= a.Length && a[..i].min() == r"], ["min"]
    )
    assert kept == ["invariant 0 <= i <= a.Length && a[..i].min() == r"] and rejected == []
