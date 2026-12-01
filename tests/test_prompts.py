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
