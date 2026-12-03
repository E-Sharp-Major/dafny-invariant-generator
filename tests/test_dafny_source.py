import pytest

from application.dafny_source import apply_invariants, find_annotated_loops
from domain import ConfigError

MARK = "// @AI : Generate Invariant"

PROGRAM = f"""method Test(a: array<int>) returns (min: int)
  requires a.Length > 0
{{
  var i: int := 0;
  var r := a[0];

  {MARK}
  while i < a.Length
  {{
    if (r > a[i]){{
      r := a[i];
    }}
    i := i + 1;
  }}

  return (r);
}}
"""

INVARIANTS = [
    "invariant 0 <= i <= a.Length",
    "invariant forall k :: 0 <= k < i ==> r <= a[k]",
    "invariant r in a[..]",
]


def loop_source(header, body="  {\n    i := i + 1;\n  }"):
    return f"method M() {{\n  {MARK}\n  {header}\n{body}\n}}\n"


def only_loop(source):
    (loop,) = find_annotated_loops(source)
    return loop


def test_finds_the_annotated_loop():
    loop = only_loop(PROGRAM)
    assert loop.annotation_line == 7 and loop.line == 8
    assert loop.head == "while i < a.Length"
    assert loop.indent == "  "
    assert loop.invariants == () and loop.other_clauses == ()
    assert PROGRAM[loop.body_start] == "{"
    assert PROGRAM[loop.keyword_start:loop.keyword_start + 5] == "while"


@pytest.mark.parametrize(
    "annotation",
    [
        "// @AI : Generate Invariant",
        "// @AI: Generate Invariant",
        "//@AI:Generate Invariant",
        "//   @AI   :   Generate   Invariant   ",
        "// @ai : generate invariant",
        "    // @AI : Generate Invariant",
    ],
)
def test_annotation_spellings(annotation):
    assert len(find_annotated_loops(f"method M() {{\n{annotation}\nwhile x {{ }}\n}}")) == 1


@pytest.mark.parametrize(
    "text",
    [
        "// @AI : Generate Invariants please",
        "// note: @AI : Generate Invariant",
        "/* @AI : Generate Invariant */",
        "// @AI : Generate",
    ],
)
def test_other_comments_are_not_annotations(text):
    assert find_annotated_loops(f"method M() {{\n{text}\nwhile x {{ }}\n}}") == []


def test_no_annotation_means_no_loops():
    assert find_annotated_loops("method M() { while x { } }") == []


def test_annotation_may_be_followed_by_blank_and_comment_lines():
    source = f"method M() {{\n{MARK}\n\n  // scanning\n  /* more */\n  while x\n  {{ }}\n}}"
    assert only_loop(source).head == "while x"


def test_annotation_not_followed_by_a_loop_is_an_error():
    with pytest.raises(ConfigError, match="line 2: the annotation must be followed by a loop"):
        find_annotated_loops(f"method M() {{\n{MARK}\n  var x := 1;\n}}")


def test_annotation_at_the_end_of_the_file_is_an_error():
    with pytest.raises(ConfigError, match="must be followed by a loop"):
        find_annotated_loops(MARK)


def test_loop_without_a_body_is_an_error():
    with pytest.raises(ConfigError, match="cannot find the body"):
        find_annotated_loops(f"{MARK}\nwhile i < n")


def test_for_loops_are_supported():
    source = loop_source("for i := 0 to n")
    loop = only_loop(source)
    assert loop.head == "for i := 0 to n"
    assert apply_invariants(source, [["invariant 0 <= i"]]) == (
        f"method M() {{\n  {MARK}\n  for i := 0 to n\n    invariant 0 <= i\n  {{\n"
        "    i := i + 1;\n  }\n}\n"
    )


def test_unannotated_loops_are_ignored():
    source = f"method M() {{\n  while a {{ }}\n  {MARK}\n  while b {{ }}\n  while c {{ }}\n}}"
    assert [loop.head for loop in find_annotated_loops(source)] == ["while b"]


def test_several_annotated_loops_are_returned_in_order():
    source = (
        f"method M() {{\n  {MARK}\n  while first {{ }}\n  {MARK}\n  while second {{ }}\n}}"
    )
    assert [loop.head for loop in find_annotated_loops(source)] == ["while first", "while second"]


def test_nested_annotated_loops():
    source = (
        f"method M() {{\n  {MARK}\n  while outer\n  {{\n    {MARK}\n    while inner\n"
        "    {\n      x := 1;\n    }\n  }\n}\n"
    )
    outer, inner = find_annotated_loops(source)
    assert outer.head == "while outer" and inner.head == "while inner"
    assert inner.indent == "    "


def test_existing_invariants_and_other_clauses_are_parsed():
    source = loop_source(
        "while i < n\n    invariant 0 <= i\n    invariant forall k :: 0 <= k < i\n"
        "      ==> a[k] > 0\n    decreases n - i\n    modifies a"
    )
    loop = only_loop(source)
    assert loop.head == "while i < n"
    assert loop.invariants == (
        "invariant 0 <= i",
        "invariant forall k :: 0 <= k < i\n      ==> a[k] > 0",
    )
    assert loop.other_clauses == ("decreases n - i", "modifies a")


def test_free_invariant_counts_as_an_invariant():
    loop = only_loop(loop_source("while x\n    free invariant y\n    invariant z"))
    assert loop.invariants == ("free invariant y", "invariant z")


@pytest.mark.parametrize(
    "header",
    [
        "while x in {1, 2}",
        "while x !in {1, 2}",
        "while i < n && s == {}",
        "while true\n    invariant s == {1, 2}",
        "while i < n\n    invariant |{i}| == 1",
        "while i < n\n    invariant forall k {:trigger a[k]} :: a[k] > 0",
        "while i < n\n    invariant m == multiset{1, 2}",
        "while i < n\n    invariant s == iset{1}",
        "while i < n\n    modifies {a, b}",
        "while i < n\n    invariant t == \"{\"",
        "while i < n\n    invariant c != '{'",
        "while i < n // {",
        "while i < n /* { */",
        "while f(i, {1}) < n",
        "while i < n\n    invariant if c then {1} else {2} == s",
    ],
)
def test_braces_inside_expressions_are_not_mistaken_for_the_body(header):
    source = f"method M() {{\n  {MARK}\n  {header}\n  {{\n    BODY\n  }}\n}}\n"
    loop = only_loop(source)
    assert source[loop.body_start:].startswith("{\n    BODY")


def test_body_brace_on_the_same_line_as_the_condition():
    source = f"method M() {{\n  {MARK}\n  while i < n {{\n    i := i + 1;\n  }}\n}}\n"
    loop = only_loop(source)
    assert loop.head == "while i < n"
    assert source[loop.body_start:].startswith("{\n    i := i + 1;")


def test_statement_between_the_annotation_and_the_loop_is_an_error():
    with pytest.raises(ConfigError, match="must be followed by a loop"):
        find_annotated_loops(f"method M() {{\n  {MARK}\n  x := 1; while i < n {{ }}\n}}\n")


def test_tab_indentation_is_reused():
    source = f"method M() {{\n\t{MARK}\n\twhile i < n\n\t{{\n\t}}\n}}\n"
    assert only_loop(source).indent == "\t"
    assert "\twhile i < n\n\t  invariant x\n\t{" in apply_invariants(source, [["invariant x"]])


def test_apply_inserts_invariants_before_the_body_brace():
    result = apply_invariants(PROGRAM, [INVARIANTS])
    assert result == PROGRAM.replace(
        "  while i < a.Length\n  {",
        "  while i < a.Length\n    invariant 0 <= i <= a.Length\n"
        "    invariant forall k :: 0 <= k < i ==> r <= a[k]\n"
        "    invariant r in a[..]\n  {",
    )


def test_apply_keeps_the_order_it_is_given():
    reversed_order = list(reversed(INVARIANTS))
    result = apply_invariants(PROGRAM, [reversed_order])
    positions = [result.index(clause) for clause in reversed_order]
    assert positions == sorted(positions)


def test_apply_replaces_existing_invariants_and_keeps_other_clauses():
    source = loop_source(
        "while i < n\n    invariant old1\n    decreases n - i\n    invariant old2\n    modifies a"
    )
    result = apply_invariants(source, [["invariant new1", "invariant new2"]])
    assert "old1" not in result and "old2" not in result
    header = result.split("while i < n")[1].split("{")[0]
    assert header.split() == ["invariant", "new1", "invariant", "new2",
                              "decreases", "n", "-", "i", "modifies", "a"]


def test_apply_with_no_invariants_strips_the_loop():
    source = loop_source("while i < n\n    invariant old")
    assert "old" not in apply_invariants(source, [[]])


def test_apply_is_idempotent():
    once = apply_invariants(PROGRAM, [INVARIANTS])
    assert apply_invariants(once, [INVARIANTS]) == once


def test_apply_replaces_the_previous_set_on_repair():
    once = apply_invariants(PROGRAM, [INVARIANTS])
    repaired = apply_invariants(once, [["invariant 0 <= i <= a.Length", "invariant r in a[..]"]])
    assert "forall" not in repaired
    assert repaired.count("invariant") == 2


def test_clauses_without_the_keyword_get_it():
    result = apply_invariants(PROGRAM, [["0 <= i", "  invariant r in a[..]  "]])
    assert "    invariant 0 <= i\n" in result
    assert "    invariant r in a[..]\n" in result


def test_blank_clauses_are_dropped():
    result = apply_invariants(PROGRAM, [["invariant x", "", "   "]])
    assert result.count("invariant") == 1


def test_multiline_clause_is_indented_under_its_keyword():
    result = apply_invariants(PROGRAM, [["invariant forall k :: 0 <= k < i\n==> r <= a[k]"]])
    assert "    invariant forall k :: 0 <= k < i\n      ==> r <= a[k]\n  {" in result


def test_everything_outside_the_loop_header_is_unchanged():
    result = apply_invariants(PROGRAM, [INVARIANTS])
    loop = only_loop(PROGRAM)
    assert result.startswith(PROGRAM[:loop.keyword_start])
    assert result.endswith(PROGRAM[loop.body_start:])


def test_brace_on_the_condition_line_moves_to_its_own_line():
    source = f"method M() {{\n  {MARK}\n  while i < n {{\n    i := i + 1;\n  }}\n}}\n"
    assert apply_invariants(source, [["invariant x"]]) == (
        f"method M() {{\n  {MARK}\n  while i < n\n    invariant x\n  {{\n    i := i + 1;\n  }}\n}}\n"
    )


def test_trailing_comment_on_the_condition_line_is_kept():
    source = loop_source("while i < n // scan")
    result = apply_invariants(source, [["invariant x"]])
    assert "while i < n // scan\n    invariant x\n  {" in result


def test_several_loops_each_get_their_own_invariants():
    source = (
        f"method M() {{\n  {MARK}\n  while first\n  {{\n    x;\n  }}\n"
        f"  {MARK}\n  while second\n  {{\n    y;\n  }}\n}}\n"
    )
    result = apply_invariants(source, [["invariant A"], ["invariant B1", "invariant B2"]])
    first, second = result.split("while second")
    assert "invariant A" in first and "invariant B" not in first
    assert "invariant B1" in second and "invariant B2" in second and "invariant A" not in second
    assert "x;" in first and "y;" in second


def test_nested_loops_are_both_filled():
    source = (
        f"method M() {{\n  {MARK}\n  while outer\n  {{\n    {MARK}\n    while inner\n"
        "    {\n      x := 1;\n    }\n  }\n}\n"
    )
    result = apply_invariants(source, [["invariant O"], ["invariant I"]])
    assert result == (
        f"method M() {{\n  {MARK}\n  while outer\n    invariant O\n  {{\n    {MARK}\n"
        "    while inner\n      invariant I\n    {\n      x := 1;\n    }\n  }\n}\n"
    )


def test_unannotated_loops_keep_their_invariants():
    source = (
        "method M() {\n  while a\n    invariant keep\n  { }\n"
        f"  {MARK}\n  while b\n  {{ }}\n}}\n"
    )
    result = apply_invariants(source, [["invariant new"]])
    assert "while a\n    invariant keep\n  { }" in result and "invariant new" in result


def test_wrong_number_of_invariant_lists_is_rejected():
    with pytest.raises(ValueError, match="got invariants for 2 loops, found 1"):
        apply_invariants(PROGRAM, [INVARIANTS, INVARIANTS])
    with pytest.raises(ValueError):
        apply_invariants(PROGRAM, [])


def test_source_without_annotations_needs_an_empty_list():
    source = "method M() { while x { } }"
    assert apply_invariants(source, []) == source


def test_crlf_line_endings_are_preserved():
    source = PROGRAM.replace("\n", "\r\n")
    assert len(find_annotated_loops(source)) == 1
    result = apply_invariants(source, [INVARIANTS])
    assert "\n" not in result.replace("\r\n", "")
    assert "    invariant r in a[..]\r\n  {" in result


def test_non_ascii_text_survives():
    source = PROGRAM.replace("var r := a[0];", "var r := a[0]; // мінімум")
    assert "// мінімум" in apply_invariants(source, [INVARIANTS])


def rules(source, index=0):
    loop = find_annotated_loops(source)[index]
    return loop.hints, loop.forbidden


LOOP = "while i < n\n{\n}\n"


def test_hint_lines_above_the_annotation_are_rules():
    source = f"// @AI : keep bounds first\n// @AI : Generate Invariant\n{LOOP}"
    assert rules(source) == (("keep bounds first",), ())


def test_hint_lines_between_annotation_and_loop_are_rules():
    source = f"// @AI : Generate Invariant\n// @AI : use r only\n{LOOP}"
    assert rules(source) == (("use r only",), ())


def test_hints_above_and_below_keep_their_order():
    source = f"// @AI : one\n// @AI : two\n// @AI : Generate Invariant\n// @AI : three\n{LOOP}"
    assert rules(source)[0] == ("one", "two", "three")


def test_indentation_and_spacing_in_hints_are_tolerated():
    source = f"  //@AI:   spaced   \n  // @AI : Generate Invariant\n{LOOP}"
    assert rules(source) == (("spaced",), ())


def test_generate_invariant_line_is_never_a_hint():
    assert rules(f"// @AI : Generate Invariant\n{LOOP}") == ((), ())


def test_a_hint_separated_by_code_or_blank_line_is_not_attached():
    source = f"// @AI : stray\nx := 1;\n// @AI : Generate Invariant\n{LOOP}"
    assert rules(source) == ((), ())
    source = f"// @AI : stray\n\n// @AI : Generate Invariant\n{LOOP}"
    assert rules(source) == ((), ())


def test_ordinary_comments_are_not_hints():
    source = f"// just a note\n// Generate Invariant\n// @AI : Generate Invariant\n{LOOP}"
    assert rules(source) == ((), ())


def test_forbid_lists_names_separated_by_commas_or_spaces():
    source = f"// @AI : forbid min, r  max\n// @AI : Generate Invariant\n{LOOP}"
    assert rules(source) == ((), ("min", "r", "max"))


@pytest.mark.parametrize("line", ["forbid min", "Forbid: min", "FORBID min"])
def test_forbid_keyword_forms(line):
    assert rules(f"// @AI : {line}\n// @AI : Generate Invariant\n{LOOP}")[1] == ("min",)


def test_repeated_forbidden_names_are_listed_once():
    source = f"// @AI : forbid min\n// @AI : forbid min, r\n// @AI : Generate Invariant\n{LOOP}"
    assert rules(source)[1] == ("min", "r")


@pytest.mark.parametrize("names", ["", "a+b", "1x", "min;"])
def test_forbid_with_bad_names_is_a_config_error(names):
    with pytest.raises(ConfigError, match="forbid"):
        find_annotated_loops(f"// @AI : forbid {names}\n// @AI : Generate Invariant\n{LOOP}")


def test_a_sentence_starting_with_forbidden_is_a_hint_not_a_directive():
    source = f"// @AI : forbidden values are negative\n// @AI : Generate Invariant\n{LOOP}"
    assert rules(source) == (("forbidden values are negative",), ())


def test_rules_belong_to_their_own_loop():
    source = (
        "// @AI : first rule\n// @AI : Generate Invariant\nwhile a\n{\n}\n"
        "// @AI : forbid z\n// @AI : Generate Invariant\nwhile b\n{\n}\n"
    )
    assert rules(source, 0) == (("first rule",), ())
    assert rules(source, 1) == ((), ("z",))


def test_rules_survive_applying_invariants():
    source = f"// @AI : keep me\n// @AI : forbid z\n// @AI : Generate Invariant\n{LOOP}"
    result = apply_invariants(source, [["invariant 0 <= i"]])
    assert result.startswith("// @AI : keep me\n// @AI : forbid z\n// @AI : Generate Invariant\n")
    assert rules(result) == (("keep me",), ("z",))


def test_hints_in_crlf_source():
    source = "// @AI : crlf hint\r\n// @AI : Generate Invariant\r\nwhile i < n\r\n{\r\n}\r\n"
    assert rules(source) == (("crlf hint",), ())


def test_a_second_generate_line_is_not_treated_as_a_hint():
    source = "// @AI : Generate Invariant\n// @AI : Generate Invariant\nwhile i < n\n{\n}\n"
    assert all(loop.hints == () for loop in find_annotated_loops(source))


DECLARED = """method Test(a: array<int>) returns (min: int)
{
  var i: int := 0;
  var r := a[0];
  // @AI : Generate Invariant
  // @AI : %s
  while i < a.Length
  {
  }
}
"""


def inferred(hint):
    loop = find_annotated_loops(DECLARED % hint)[0]
    return loop.forbidden


@pytest.mark.parametrize(
    ("hint", "names"),
    [
        ("Using min is forbidden", ("min",)),
        ('You can\'t use "min" variable in invariants', ("min",)),
        ("do not use min", ("min",)),
        ("Do not use r", ("r",)),
        ("Don\u2019t use min", ("min",)),
        ("Avoid using `min`", ("min",)),
        ("Without using min", ("min",)),
        ("don't use the variable min", ("min",)),
        ("the variable 'min' is not allowed to be used", ("min",)),
        ("min must not be used", ("min",)),
        ("min cannot be mentioned", ("min",)),
        ("r is forbidden", ("r",)),
        ("Do not mention min, r and i", ("min", "r", "i")),
        ("never reference min or r", ("min", "r")),
    ],
)
def test_clear_prohibitions_in_plain_words_become_forbidden_names(hint, names):
    assert inferred(hint) == names


@pytest.mark.parametrize(
    "hint",
    [
        "Check boundaries of i first, then existence of r in a, then check that r is <= than all elements in a",
        "don't use a variable",
        "Never forget the bounds of i",
        "use min",
        "r is used to hold the minimum",
        "min is the result",
        "Do not use in",
        "the result must be in a",
        "Do not use foo",
    ],
)
def test_ordinary_hints_do_not_forbid_anything(hint):
    assert inferred(hint) == ()


def test_unquoted_names_must_be_declared_in_the_program():
    assert inferred("Do not use foo") == ()
    assert inferred('Do not use "foo"') == ("foo",)


def test_names_in_comments_and_strings_do_not_count_as_declared():
    source = DECLARED % "Do not use ghost" + '// var ghost := 1\nvar s := "var ghost";\n'
    assert find_annotated_loops(source)[0].forbidden == ()


def test_inferred_names_remember_which_hint_they_came_from():
    loop = find_annotated_loops(DECLARED % "Using min is forbidden")[0]
    assert loop.inferred == (("min", "Using min is forbidden"),)
    assert loop.hints == ("Using min is forbidden",)


def test_explicit_forbid_is_not_listed_as_inferred_and_names_are_not_repeated():
    source = DECLARED % "Do not use min"
    source = source.replace("  // @AI : Do not use min", "  // @AI : forbid min\n  // @AI : Do not use min")
    loop = find_annotated_loops(source)[0]
    assert loop.forbidden == ("min",) and loop.inferred == ()


def test_declared_names_cover_parameters_returns_vars_and_for_variables():
    source = (
        "method M(a: array<int>, n: nat) returns (res: int, ok: bool)\n{\n  var x := 1;\n"
        "  // @AI : Generate Invariant\n  // @AI : Do not use a, res, ok, n, x, idx\n"
        "  for idx := 0 to n\n  {\n  }\n}\n"
    )
    assert set(find_annotated_loops(source)[0].forbidden) == {"res", "ok", "n", "x", "idx"}
