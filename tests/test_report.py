import pytest

from application.pipeline import Attempt, PipelineResult
from domain import Usage
from application.report import ReportInfo, categorize, count_categories, render_report, summary

INFO = ReportInfo("test.dfy", "qwen2.5-coder-3b-instruct", "lmstudio", 0.6, 10)

ENTRY = "program.dfy(15,18): Error: this loop invariant could not be proved on entry\n | ..."
MAINTAINED = "program.dfy(12,26): Error: this invariant could not be proved to be maintained by the loop"
POST = "program.dfy(20,2): Error: a postcondition could not be proved on this return path"
UNINIT = "program.dfy(14,14): Error: variable 'min', which is subject to definite-assignment rules, might be uninitialized here"


def attempt(number, errors=(), stage="generation", rejected=(), repeated=False, ok=False, source=None, usage=Usage(), dafny_seconds=0.0):
    return Attempt(
        number=number, stage=stage, temperature=0.6, invariants=(("invariant a",),),
        rejected=tuple(rejected), errors=tuple(errors), ok=ok or not errors,
        source=source or f"src{number}", repeated=repeated, usage=usage, dafny_seconds=dafny_seconds,
    )


def result(attempts, **kwargs):
    best = min(attempts, key=lambda a: (len(a.errors), -a.number)) if attempts else None
    fields = dict(
        ok=bool(best and best.ok), source=best.source if best else None,
        invariants=best.invariants if best else (), errors=best.errors if best else (),
        repair_rounds=len(attempts) - 1 if attempts else 0, attempts=tuple(attempts),
        baseline_errors=(POST,), rules=((),),
    )
    fields.update(kwargs)
    return PipelineResult(**fields) # type: ignore


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ENTRY, "invariant not established on entry"),
        (MAINTAINED, "invariant not maintained by the loop"),
        (POST, "postcondition not proved"),
        (UNINIT, "uses a variable that is not assigned yet"),
        ("program.dfy(1,1): Error: index out of range", "index out of range"),
        ("program.dfy(1,1): Error: assertion might not hold", "assertion not proved"),
        ("verification timed out after 60 seconds", "verification timed out"),
        ("program.dfy(1,1): Error: unresolved identifier: x", "syntax or type error"),
        ("program.dfy(1,1): Error: invalid NameSegment", "syntax or type error"),
        ("something else entirely", "other"),
        ("", "other"),
    ],
)
def test_categorize(error, expected):
    assert categorize(error) == expected


def test_only_the_first_line_decides_the_category():
    error = MAINTAINED + "\n Related message: loop invariant violation, could not be proved on entry"
    assert categorize(error) == "invariant not maintained by the loop"


def test_count_categories_orders_by_frequency():
    assert count_categories([MAINTAINED, ENTRY, MAINTAINED]) == [
        ("invariant not maintained by the loop", 2),
        ("invariant not established on entry", 1),
    ]


def test_summary_names_the_best_attempt_and_its_problems():
    lines = summary(result([attempt(1, [MAINTAINED, ENTRY, ENTRY]), attempt(2, [ENTRY], "repair 1")]))
    assert lines[0] == "best attempt: #2 (repair 1), 1 error(s), 2 attempt(s) in total"
    assert lines[1] == "  1x invariant not established on entry"


def test_summary_without_attempts():
    assert summary(result([], llm_error="x")) == ["no candidate program was produced"]


def row(text, cell):
    """The report line that starts with ``cell`` after the table header, split on 2+ spaces"""
    import re
    line = next(l for l in text.splitlines() if l.lstrip().startswith(cell))
    return re.split(r"\s{2,}", line.strip())


def test_report_header_and_settings():
    text = render_report(result([attempt(1, [ENTRY])]), INFO)
    lines = text.splitlines()
    assert lines[0] == "Invariant generation report: test.dfy"
    assert lines[1] == "=" * len(lines[0])
    assert row(text, "Outcome") == ["Outcome", "not verified"]
    assert row(text, "Model") == ["Model", "qwen2.5-coder-3b-instruct (lmstudio), temperature 0.6"]
    assert row(text, "Repair rounds") == ["Repair rounds", "0 of 10 allowed"]


def test_facts_are_aligned_in_one_column():
    lines = render_report(result([attempt(1, [ENTRY])]), INFO).splitlines()[3:9]
    assert len({line.index("  ") + 2 for line in lines}) == 1 or len({len(l) - len(l.split("  ", 1)[1].lstrip()) for l in lines}) == 1
    assert [line.split("  ")[0] for line in lines] == ["Outcome", "Model", "Repair rounds", "Time", "Tokens", "Verifier runs"]


def test_report_uses_no_markdown_tables_or_bullets():
    attempts = [attempt(1, [MAINTAINED, ENTRY]), attempt(2, [ENTRY], "repair 1", rejected=["x"])]
    text = render_report(result(attempts, repair_rounds=1, note="stuck"), INFO)
    for line in text.splitlines():
        if not line.startswith("    "):
            assert not line.startswith(("|", "- ", "#", "```")) and "---" not in line and " | " not in line


def test_report_lists_every_attempt_in_aligned_columns():
    attempts = [
        attempt(1, [MAINTAINED, ENTRY]),
        attempt(2, [ENTRY], "repair 1", rejected=["invariant min <= 1  [mentions forbidden `min`]"]),
        attempt(3, [ENTRY], "repair 2", repeated=True),
    ]
    text = render_report(result(attempts), INFO)
    header = next(l for l in text.splitlines() if "stage" in l and "Dafny" in l)
    rows = [l for l in text.splitlines() if l.lstrip()[:1] in "123" and l.lstrip()[1:3] == "  "]
    assert len(rows) == 3
    assert row(text, "1  ") == ["1", "generation", "0.6", "2", "invariant not maintained by the loop", "0", "0", "0", "?", "0.0 s", "0.0 s"]
    assert row(text, "2  ")[:7] == ["2", "repair 1", "0.6", "1", "invariant not established on entry", "1", "0"]
    assert row(text, "3  ")[1] == "repair 2 (repeated)"
    assert all(r.index(word) == header.index("stage") for r, word in zip(rows, ["generation", "repair 1", "repair 2"]))
    assert header.rstrip().endswith("Dafny") and all(r.rstrip().endswith(" s") for r in rows)
    assert len({len(r.rstrip()) for r in [header, *rows]}) == 1
    assert row(text, "Verifier runs") == ["Verifier runs", "2 (1 repeated programs reused)"]


def test_numbers_are_right_aligned_and_text_left_aligned():
    attempts = [attempt(9, [ENTRY] * 10), attempt(10, [ENTRY], "repair 1")]
    text = render_report(result(attempts), INFO)
    lines = text.splitlines()
    header = next(l for l in lines if "stage" in l and "Dafny" in l)
    nine = next(l for l in lines if l.split()[:1] == ["9"])
    ten = next(l for l in lines if l.split()[:1] == ["10"])
    errors_end = header.index("errors") + len("errors")
    assert nine[:errors_end].endswith("10") and ten[:errors_end].endswith(" 1")
    assert nine.index("generation") == ten.index("repair 1") == header.index("stage")


def test_report_explains_why_it_did_not_verify():
    attempts = [
        attempt(1, [MAINTAINED, ENTRY, ENTRY], rejected=["x", "y"]),
        attempt(2, [ENTRY], "repair 1"),
        attempt(3, [ENTRY], "repair 2", repeated=True, source="src2"),
    ]
    text = render_report(result(attempts, repair_rounds=1, note="the model returned already-tried invariants 3 times in a row"), INFO)
    assert "Why it did not verify\n=====================" in text
    assert "1. No attempt verified. The closest one (#2) still has 1 error(s)." in text
    assert "3 Dafny error(s) over all attempts: invariant not established on entry." in text
    assert "1 Dafny error(s) over all attempts: invariant not maintained by the loop." in text
    assert "already-tried invariant list in 1 round(s)" in text
    assert "2 generated invariant(s) broke the author's rules" in text
    assert "The model returned already-tried invariants 3 times in a row." in text
    assert "The repair rounds ran out" in text


def test_repeated_attempts_do_not_double_count_errors():
    attempts = [attempt(1, [ENTRY]), attempt(2, [ENTRY], "repair 1", repeated=True, source="src1")]
    text = render_report(result(attempts), INFO)
    assert "1 Dafny error(s) over all attempts: invariant not established on entry." in text


def test_report_for_a_model_failure_without_attempts():
    text = render_report(result([], llm_error="read timed out"), INFO)
    assert row(text, "Outcome")[1] == "stopped, the model request failed: read timed out"
    assert "The model request failed and the run stopped early: read timed out" in text
    assert "The model produced no program that could be verified." in text
    assert "Best attempt" not in text


def test_report_for_a_model_failure_after_attempts():
    text = render_report(result([attempt(1, [ENTRY])], llm_error="gone"), INFO)
    assert "stopped, the model request failed: gone" in text
    assert "Best attempt (#1)\n=================" in text


def test_verified_report_shows_the_invariants_and_no_failure_section():
    text = render_report(result([attempt(1, [], source="ok-src")]), INFO)
    assert row(text, "Outcome") == ["Outcome", "verified"]
    assert "Verified invariants\n===================\n\nLoop 1:\n    invariant a\n" in text
    assert "Why it did not verify" not in text


def test_report_when_the_program_needs_no_invariants():
    text = render_report(result([], ok=True, source="bare"), INFO)
    assert "already verifies without invariants" in text


def test_best_attempt_section_shows_remaining_errors_and_rejections():
    text = render_report(
        result([attempt(1, [MAINTAINED], rejected=["invariant min <= 1  [mentions forbidden `min`]"])]),
        INFO,
    )
    assert "Remaining Dafny errors:\n\n    " + MAINTAINED in text
    assert "Rejected by the author's rules before verification:\n\n    invariant min <= 1  [mentions forbidden `min`]" in text


def test_annotation_rules_are_aligned_under_their_loop():
    text = render_report(result([attempt(1, [ENTRY])], rules=(("forbid min", "keep bounds"), ())), INFO)
    assert "Loop 1  forbid min\n        keep bounds\nLoop 2  no extra rules\n" in text


def test_baseline_errors_are_indented():
    text = render_report(result([attempt(1, [ENTRY])]), INFO)
    assert "    a postcondition could not be proved on this return path" not in text
    assert "    " + POST in text


def test_multi_line_errors_are_indented_on_every_line():
    text = render_report(result([attempt(1, ["first line\nsecond line"])]), INFO)
    assert "    first line\n    second line" in text


def test_report_without_baseline_errors():
    text = render_report(result([attempt(1, [ENTRY])], baseline_errors=()), INFO)
    assert "Dafny on the program without invariants\n=======================================\n\nNo errors." in text


def test_report_shows_total_and_split_times():
    text = render_report(
        result([attempt(1, [ENTRY])], total_seconds=692.0, model_seconds=680.2, dafny_seconds=11.8),
        INFO,
    )
    assert row(text, "Time") == ["Time", "11 min 32 s in total, model 11 min 20 s, Dafny 11.8 s"]


def test_attempt_rows_show_model_and_dafny_time():
    slow = Attempt(
        number=1, stage="generation", temperature=0.6, invariants=(("invariant a",),),
        rejected=(), errors=(ENTRY,), ok=False, source="s", model_seconds=301.2, dafny_seconds=4.04,
    )
    text = render_report(result([slow]), INFO)
    assert row(text, "1  ")[-2:] == ["5 min 01 s", "4.0 s"]


def test_attempt_without_errors_shows_none_as_main_problem():
    text = render_report(result([attempt(1, [], source="ok")]), INFO)
    assert row(text, "1  ")[4] == "none"


def test_errors_are_separated_by_a_blank_line():
    text = render_report(result([attempt(1, ["first", "second"])], baseline_errors=("one", "two")), INFO)
    assert "    one\n\n    two\n" in text
    assert "    first\n\n    second\n" in text


def test_tokens_are_listed_as_a_fact_and_per_attempt():
    attempts = [
        attempt(1, [ENTRY], usage=Usage(800, 1300, 1200)),
        attempt(2, [], "repair 1", usage=Usage(900, 100)),
    ]
    text = render_report(result(attempts, usage=Usage(1700, 1400, 1200)), INFO)
    assert row(text, "Tokens") == ["Tokens", "prompt 1700, answer 200, thinking 1200, total 3100"]
    header = next(l for l in text.splitlines() if "stage" in l and "Dafny" in l)
    assert "prompt" in header and "answer" in header and "thinking" in header
    assert row(text, "1  ")[5:9] == ["0", "800", "100", "1200"]
    assert row(text, "2  ")[5:9] == ["0", "900", "100", "?"]


def test_estimated_thinking_is_marked_in_the_report():
    text = render_report(result([attempt(1)], usage=Usage(10, 100, 60, estimated=True)), INFO)
    assert row(text, "Tokens")[1] == "prompt 10, answer 40, thinking 60 (estimated), total 110"


def test_a_truncated_reply_is_one_of_the_reasons():
    text = render_report(result([attempt(1, [ENTRY])], truncated_replies=2), INFO)
    assert "2 model reply(ies) hit the token limit" in text and "--max-tokens" in text


def test_no_truncation_reason_when_nothing_was_cut_off():
    assert "token limit" not in render_report(result([attempt(1, [ENTRY])]), INFO)


def test_the_time_and_token_columns_are_right_aligned():
    attempts = [
        attempt(1, [ENTRY], usage=Usage(5, 7), dafny_seconds=4.2),
        attempt(2, [ENTRY], "repair 1", usage=Usage(1500, 20000, 100), dafny_seconds=692.0),
    ]
    text = render_report(result(attempts), INFO)
    rows = [l for l in text.splitlines() if l.lstrip().startswith(("1  ", "2  ")) and "repair" in l or l.lstrip().startswith("1  generation")]
    header = next(l for l in text.splitlines() if "stage" in l and "Dafny" in l)
    assert len({len(r.rstrip()) for r in [header, *rows]}) == 1
    assert rows[0].rstrip().endswith("     4.2 s") and rows[1].rstrip().endswith("11 min 32 s")
