import pytest

from application.loop_bounds import bound_invariants

PREFIX = "method M(a: array<int>, n: int)\n{\n  var i := 0;\n  var j := a.Length;\n"


def bounds(head, prefix=PREFIX):
    return bound_invariants(prefix + "  ", head, len(prefix) + 2)


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        ("while i < a.Length", ["invariant 0 <= i <= a.Length"]),
        ("while a.Length > i", ["invariant 0 <= i <= a.Length"]),
        ("while i <= n", ["invariant 0 <= i <= n + 1"]),
        ("while n >= i", ["invariant 0 <= i <= n + 1"]),
        ("while j > 0", ["invariant 0 <= j <= a.Length"]),
        ("while j >= 1", ["invariant 0 <= j <= a.Length"]),
        ("while i < |a[..]|", ["invariant 0 <= i <= |a[..]|"]),
        ("while i <= n - 1", ["invariant 0 <= i <= (n - 1) + 1"]),
    ],
)
def test_bounds_follow_the_comparison(head, expected):
    assert bounds(head) == expected


def test_conjuncts_are_split_and_unrelated_ones_are_skipped():
    assert bounds("while i < a.Length && !found && a[i] != 3") == ["invariant 0 <= i <= a.Length"]
    assert bounds("while j > 0 && i < n") == [
        "invariant 0 <= j <= a.Length",
        "invariant 0 <= i <= n",
    ]


def test_a_conjunct_inside_brackets_is_not_split():
    assert bounds("while i < f(x && y)") == ["invariant 0 <= i <= f(x && y)"]


@pytest.mark.parametrize(
    "head",
    ["while x", "while i < n || done", "while a ==> b", "for i := 0 to n", "while i < i + 1", "while 1 < 2"],
)
def test_conditions_without_a_clear_counter_give_nothing(head):
    assert bounds(head) == []


def test_the_start_value_is_the_last_assignment_before_the_loop():
    prefix = "  var k := 3;\n  k := 5;\n"
    assert bounds("while k < n", prefix) == ["invariant 5 <= k <= n"]


def test_a_typed_declaration_is_understood():
    assert bounds("while k < n", "  var k: int := 2;\n") == ["invariant 2 <= k <= n"]


def test_a_start_value_in_a_comment_is_ignored():
    assert bounds("while k < n", "  // k := 7;\n  var k := 1;\n") == ["invariant 1 <= k <= n"]


def test_an_unknown_start_falls_back_to_zero():
    assert bounds("while k < n", "  // nothing\n") == ["invariant 0 <= k <= n"]


def test_a_start_that_depends_on_the_variable_itself_is_not_used():
    assert bounds("while k < n", "  k := k + 1;\n") == ["invariant 0 <= k <= n"]


def test_a_decreasing_counter_uses_its_start_as_the_upper_bound():
    assert bounds("while j > 2", "  var j := n;\n") == ["invariant 2 <= j <= n"]
    assert bounds("while j >= 3", "  var j := n;\n") == ["invariant 2 <= j <= n"]
    assert bounds("while j >= 0", "  var j := n;\n") == ["invariant -1 <= j <= n"]


def test_the_same_bound_is_not_repeated():
    assert bounds("while i < n && i < n") == ["invariant 0 <= i <= n"]
