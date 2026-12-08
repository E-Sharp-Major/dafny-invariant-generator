import pytest

from application.prompts import (
    SYSTEM_PROMPT,
    THIS_LOOP,
    generation_messages,
    repair_messages,
)

MARK = "// @AI : Generate Invariant"

ONE_LOOP = f"""method Test(a: array<int>) returns (min: int)
  ensures min in a[..]
{{
  var i: int := 0;
  var r := a[0];

  {MARK}
  while i < a.Length
  {{
    i := i + 1;
  }}
  return (r);
}}
"""

TWO_LOOPS = f"""method M()
{{
  {MARK}
  while first
    invariant OLD_FIRST
  {{
    x;
  }}
  {MARK}
  while second
    invariant OLD_SECOND
  {{
    y;
  }}
}}
"""


def user_text(messages):
    return messages[1].content


def test_generation_messages_have_system_then_user_roles():
    messages = generation_messages(ONE_LOOP, 0)
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[0].content == SYSTEM_PROMPT


def test_generation_prompt_contains_the_program_and_one_marker():
    text = user_text(generation_messages(ONE_LOOP, 0))
    assert "BEGIN DAFNY" in text and "END DAFNY" in text
    assert "ensures min in a[..]" in text and "var r := a[0];" in text
    assert text.count(f"<-- {THIS_LOOP}") == 1
    assert f"{MARK}  <-- {THIS_LOOP}\n  while i < a.Length" in text


def test_generation_prompt_has_no_existing_invariants_for_the_target_loop():
    text = user_text(generation_messages(TWO_LOOPS, 0))
    assert "OLD_FIRST" not in text


def test_generation_prompt_keeps_other_loops_invariants():
    text = user_text(generation_messages(TWO_LOOPS, 0))
    assert "OLD_SECOND" in text


def test_marker_goes_on_the_requested_loop():
    marker = f"<-- {THIS_LOOP}"
    first = user_text(generation_messages(TWO_LOOPS, 0))
    second = user_text(generation_messages(TWO_LOOPS, 1))
    assert first.index(marker) < first.index("while first")
    assert "OLD_SECOND" in first and "OLD_FIRST" not in first
    assert second.index("while first") < second.index(marker) < second.index("while second")
    assert "OLD_FIRST" in second and "OLD_SECOND" not in second


@pytest.mark.parametrize("index", [-1, 1, 5])
def test_loop_index_out_of_range(index):
    with pytest.raises(IndexError, match="out of range, found 1 annotated loops"):
        generation_messages(ONE_LOOP, index)
    with pytest.raises(IndexError):
        repair_messages(ONE_LOOP, index, ["error"])


def test_marker_survives_windows_line_endings():
    text = user_text(generation_messages(ONE_LOOP.replace("\n", "\r\n"), 0))
    assert f"{MARK}  <-- {THIS_LOOP}\r\n" in text


def test_repair_prompt_shows_current_invariants_and_errors():
    candidate = ONE_LOOP.replace(
        "while i < a.Length\n", "while i < a.Length\n    invariant CURRENT_ONE\n    invariant CURRENT_TWO\n"
    )
    errors = ["program.dfy(9,5): Error: index out of range", "program.dfy(3,2): Error: other"]
    text = user_text(repair_messages(candidate, 0, errors))
    assert text.index("CURRENT_ONE") < text.index("CURRENT_TWO")
    assert "index out of range\n\nprogram.dfy(3,2): Error: other" in text
    assert text.count(f"<-- {THIS_LOOP}") == 1
    assert "complete corrected list" in text and "in the order they must appear" in text


def test_repair_prompt_keeps_the_target_loops_invariants_unlike_generation():
    assert "OLD_FIRST" in user_text(repair_messages(TWO_LOOPS, 0, ["e"]))


def test_system_prompt_states_the_rules_that_matter():
    assert "Order matters" in SYSTEM_PROMPT
    assert "equality is written ==" in SYSTEM_PROMPT
    assert "one `invariant ...` clause per line" in SYSTEM_PROMPT
    assert "THIS LOOP" in SYSTEM_PROMPT


def test_prompts_do_not_modify_the_callers_source():
    before = TWO_LOOPS
    generation_messages(TWO_LOOPS, 0)
    assert TWO_LOOPS == before


def test_no_template_placeholder_reaches_the_model():
    messages = generation_messages(ONE_LOOP, 0) + repair_messages(ONE_LOOP, 0, ["error"])
    for message in messages:
        for placeholder in ("{this_loop_mark}", "{source}", "{errors}"):
            assert placeholder not in message.content


def test_generation_and_repair_use_the_same_system_prompt():
    assert generation_messages(ONE_LOOP, 0)[0].content == SYSTEM_PROMPT
    assert repair_messages(ONE_LOOP, 0, ["error"])[0].content == SYSTEM_PROMPT


def test_every_prompt_names_the_marker_with_the_shared_constant():
    assert f"marked {THIS_LOOP}" in SYSTEM_PROMPT
    assert f"marked {THIS_LOOP}" in generation_messages(ONE_LOOP, 0)[1].content
    assert f"marked {THIS_LOOP}" in repair_messages(ONE_LOOP, 0, ["e"])[1].content


def test_braces_in_the_program_and_errors_are_kept_literally():
    source = ONE_LOOP.replace("i := i + 1;", "s := {1, 2} + {source};")
    text = user_text(repair_messages(source, 0, ["bad {errors} here"]))
    assert "{1, 2} + {source};" in text and "bad {errors} here" in text


def test_baseline_errors_are_added_to_the_generation_prompt():
    text = user_text(generation_messages(ONE_LOOP, 0, ["program.dfy(9,3): Error: post X", "Error: Y"]))
    assert "Before any invariants were added" in text
    assert "program.dfy(9,3): Error: post X\n\nError: Y" in text
    assert text.index("END DAFNY") < text.index("post X")


def test_generation_prompt_without_baseline_errors_has_no_baseline_section():
    assert "Before any invariants" not in user_text(generation_messages(ONE_LOOP, 0))
    assert generation_messages(ONE_LOOP, 0, []) == generation_messages(ONE_LOOP, 0)


def test_baseline_errors_with_braces_are_kept_literally():
    text = user_text(generation_messages(ONE_LOOP, 0, ["bad {source} {errors} here"]))
    assert "bad {source} {errors} here" in text


RULED = ONE_LOOP.replace(
    f"  {MARK}", f"  // @AI : forbid min, r\n  // @AI : bounds first please\n  {MARK}"
)


def test_system_prompt_has_the_common_rules():
    for fragment in ("0 <= i <= n", "never `i < n`", "already have a value before the loop",
                     "is not constant", "forall k :: 0 <= k < i", "true on entry", "i - 1 or i + 1"):
        assert fragment in SYSTEM_PROMPT


def test_author_rules_are_listed_for_the_marked_loop():
    from application.prompts import rules_of

    assert rules_of(RULED, 0) == [
        "bounds first please",
        "Never mention these variables in an invariant: `min`, `r`",
    ]
    assert rules_of(ONE_LOOP, 0) == []


@pytest.mark.parametrize(
    "messages",
    [generation_messages(RULED, 0), repair_messages(RULED, 0, ["e"])],
    ids=["generation", "repair"],
)
def test_author_rules_section_is_in_both_prompts(messages):
    text = user_text(messages)
    assert "Rules from the author of the program" in text
    assert "- bounds first please" in text
    assert "- Never mention these variables in an invariant: `min`, `r`" in text
    assert text.index("END DAFNY") < text.index("Rules from the author")


def test_no_rules_section_without_rules():
    assert "Rules from the author" not in user_text(generation_messages(ONE_LOOP, 0))
    assert "Rules from the author" not in user_text(repair_messages(ONE_LOOP, 0, ["e"]))


def test_rules_of_the_other_loop_are_not_shown():
    source = (
        f"// @AI : rule for first\n{MARK}\nwhile a\n{{\n}}\n"
        f"// @AI : rule for second\n{MARK}\nwhile b\n{{\n}}\n"
    )
    assert "rule for second" not in user_text(generation_messages(source, 0)).split("END DAFNY")[1]
    assert "rule for first" not in user_text(generation_messages(source, 1)).split("END DAFNY")[1]


def test_tried_lists_are_added_to_the_repair_prompt():
    text = user_text(repair_messages(ONE_LOOP, 0, ["e"], [["invariant x", "invariant y"], ["invariant z"]]))
    assert "already tried" in text
    assert "invariant x\ninvariant y\n\ninvariant z" in text


def test_empty_tried_lists_are_skipped():
    text = user_text(repair_messages(ONE_LOOP, 0, ["e"], [[], ["invariant z"]]))
    assert "invariant z" in text.split("already tried")[1]
    assert "\n\n\n\n" not in text


def test_no_tried_section_without_tried_lists():
    assert "already tried" not in user_text(repair_messages(ONE_LOOP, 0, ["e"]))
    assert "already tried" not in user_text(repair_messages(ONE_LOOP, 0, ["e"], []))


def test_generation_prompt_never_has_a_tried_section():
    assert "already tried" not in user_text(generation_messages(RULED, 0, ["base error"]))


def test_rules_with_braces_are_kept_literally():
    source = ONE_LOOP.replace(f"  {MARK}", f"  // @AI : use {{set}} {{source}}\n  {MARK}")
    assert "use {set} {source}" in user_text(generation_messages(source, 0))


def test_rejected_invariants_are_listed_in_the_repair_prompt():
    text = user_text(repair_messages(RULED, 0, ["e"], rejected=["invariant min <= r  [mentions forbidden `min`]"]))
    assert "discarded because they break the author's rules" in text
    assert "invariant min <= r  [mentions forbidden `min`]" in text
    assert text.index("Rules from the author") < text.index("discarded")


def test_rejected_comes_before_the_tried_lists():
    text = user_text(repair_messages(RULED, 0, ["e"], [["invariant x"]], ["invariant bad"]))
    assert text.index("discarded") < text.index("already tried")


def test_no_rejected_section_by_default():
    assert "discarded" not in user_text(repair_messages(RULED, 0, ["e"]))
    assert "discarded" not in user_text(repair_messages(RULED, 0, ["e"], rejected=[]))


def test_the_bound_from_the_loop_condition_is_in_the_generation_prompt():
    prompt = generation_messages(ONE_LOOP, 0)[1].content
    assert "Start your list with this invariant:\ninvariant 0 <= i <= a.Length" in prompt
    assert prompt.index("END DAFNY") < prompt.index("invariant 0 <= i <= a.Length")


def test_the_bound_is_in_the_repair_prompt_too():
    prompt = repair_messages(ONE_LOOP, 0, ["program.dfy(9,2): Error: bad"])[1].content
    assert "Start your list with this invariant:\ninvariant 0 <= i <= a.Length" in prompt


def test_several_bounds_use_the_plural():
    source = ONE_LOOP.replace("while i < a.Length", "while i < a.Length && r < 5").replace(
        "var r := a[0];", "var r := 0;"
    )
    prompt = generation_messages(source, 0)[1].content
    assert "Start your list with these invariants:\ninvariant 0 <= i <= a.Length\ninvariant 0 <= r <= 5" in prompt


def test_the_bounds_come_before_the_authors_rules():
    source = ONE_LOOP.replace(MARK, f"// @AI : check r first\n  {MARK}")
    prompt = generation_messages(source, 0)[1].content
    assert prompt.index("Start your list with") < prompt.index("Rules from the author")


def test_a_condition_without_a_counter_adds_no_bound_section():
    source = ONE_LOOP.replace("while i < a.Length", "while keep")
    assert "Start your list with" not in generation_messages(source, 0)[1].content


def test_the_bound_is_taken_from_the_loop_that_is_asked_about():
    first = generation_messages(TWO_LOOPS, 0)[1].content
    assert "Start your list with" not in first


def test_the_author_hint_does_not_replace_the_computed_bound():
    prompt = generation_messages(ONE_LOOP.replace(MARK, f"// @AI : Check boundaries of i first\n  {MARK}"), 0)[1].content
    assert "Check boundaries of i first" in prompt and "invariant 0 <= i <= a.Length" in prompt


def test_the_system_prompt_asks_for_one_property_per_line_without_loop_guards():
    assert "One property per `invariant` line" in SYSTEM_PROMPT
    assert "0 <= i < n ==> ..." in SYSTEM_PROMPT and "the guard is false" in SYSTEM_PROMPT


def test_the_system_prompt_warns_about_the_empty_prefix():
    assert "the processed prefix is empty" in SYSTEM_PROMPT
    assert "`r in a[..i]`" in SYSTEM_PROMPT and "`0 < i ==> ...`" in SYSTEM_PROMPT
    assert "A `forall` over the prefix is true for an empty prefix" in SYSTEM_PROMPT
