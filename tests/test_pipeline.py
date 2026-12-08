import logging

import pytest

from application.dafny_source import find_annotated_loops as find_annotated
from application.generator import InvariantGenerator
from application.pipeline import Pipeline, _faulty_loops
from application.ports import LLMClient, Verifier
from domain import (
    Completion,
    Usage,
    ConfigError,
    DafnySyntaxError,
    GenParams,
    LLMUnavailableError,
    ModelNotFoundError,
    VerificationResult,
)

ONE_LOOP = """method M(a: array<int>)
{
  var i := 0;
  // @AI : Generate Invariant
  while i < a.Length
  {
    i := i + 1;
  }
}
"""

TWO_LOOPS = """method M(a: array<int>)
{
  var i := 0;
  // @AI : Generate Invariant
  while i < a.Length
    invariant i >= 0
  {
    i := i + 1;
  }
  var j := 0;
  // @AI : Generate Invariant
  while j < a.Length
    invariant j >= 0
  {
    j := j + 1;
  }
}
"""

OK = VerificationResult(ok=True)


def failed(*errors):
    return VerificationResult(ok=False, errors=tuple(errors))


BASELINE = failed("program.dfy(1,1): Error: a postcondition could not be proved")


class ScriptedClient(LLMClient):
    def __init__(self, *replies):
        self.replies = list(replies)
        self.usage = Usage()
        self.finish_reason = None
        self.requests = []
        self.temperatures = []

    @classmethod
    def from_config(cls, cfg):
        return cls()

    def complete(self, messages, params):
        self.requests.append(list(messages))
        self.temperatures.append(params.temperature)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, self.usage, self.finish_reason)


class ScriptedVerifier(Verifier):
    def __init__(self, *results, syntax=OK, baseline=BASELINE):
        self.results = [baseline, *results]
        self.sources = []
        self.baseline_source = None
        self.syntax = syntax
        self.syntax_sources = []

    def check_syntax(self, source):
        self.syntax_sources.append(source)
        return self.syntax

    def verify(self, source):
        if self.baseline_source is None:
            self.baseline_source = source
            return self.results.pop(0)
        self.sources.append(source)
        return self.results.pop(0)


def build(client, verifier, rounds=3, **hooks):
    generator = InvariantGenerator(client, GenParams(model="m"))
    return Pipeline(generator, verifier, rounds, **hooks)


def line_of(source, text):
    return next(n for n, line in enumerate(source.splitlines(), 1) if text in line)


def test_source_without_annotation_is_a_config_error_and_calls_nothing():
    client, verifier = ScriptedClient(), ScriptedVerifier()
    with pytest.raises(ConfigError, match="no `// @AI : Generate Invariant` annotation"):
        build(client, verifier).run("method M() {}\n")
    assert client.requests == [] and verifier.sources == []


def test_generated_invariants_are_inserted_and_verified():
    client, verifier = ScriptedClient("invariant 0 <= i"), ScriptedVerifier(OK)
    result = build(client, verifier).run(ONE_LOOP)
    assert result.ok and result.repair_rounds == 0 and result.errors == ()
    assert result.invariants == (("invariant 0 <= i",),)
    assert "    invariant 0 <= i\n  {" in result.source
    assert verifier.sources == [result.source]
    assert len(client.requests) == 1


def test_the_original_program_text_is_kept():
    result = build(ScriptedClient("invariant 0 <= i"), ScriptedVerifier(OK)).run(ONE_LOOP)
    assert "while i < a.Length" in result.source and "i := i + 1;" in result.source
    assert "// @AI : Generate Invariant" in result.source


def test_repair_replaces_the_complete_list_and_verifies_again():
    client = ScriptedClient("invariant 0 <= i", "invariant 0 <= i <= a.Length\ninvariant true")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)
    result = build(client, verifier).run(ONE_LOOP)
    assert result.ok and result.repair_rounds == 1
    assert result.invariants == (("invariant 0 <= i <= a.Length", "invariant true"),)
    assert "invariant 0 <= i\n" not in verifier.sources[1]
    assert verifier.sources[0] != verifier.sources[1]


def test_repair_prompt_carries_the_dafny_errors_and_current_invariants():
    client = ScriptedClient("invariant 0 <= i", "invariant 0 <= i && true")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: boom"), OK)
    build(client, verifier).run(ONE_LOOP)
    prompt = client.requests[1][1].content
    assert "program.dfy(6,4): Error: boom" in prompt and "invariant 0 <= i" in prompt


def test_zero_repair_iterations_never_calls_repair():
    client = ScriptedClient("invariant 0 <= i")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"))
    result = build(client, verifier, rounds=0).run(ONE_LOOP)
    assert not result.ok and result.repair_rounds == 0
    assert result.errors == ("program.dfy(6,4): Error: bad",)
    assert len(client.requests) == 1 and len(verifier.sources) == 1


def test_repair_stops_after_the_configured_number_of_rounds():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant a", "invariant b", "invariant c")
    verifier = ScriptedVerifier(bad, bad, bad)
    result = build(client, verifier, rounds=2).run(ONE_LOOP)
    assert not result.ok and result.repair_rounds == 2
    assert len(client.requests) == 3 and len(verifier.sources) == 3
    assert result.invariants == (("invariant c",),)


def test_stops_as_soon_as_a_repair_verifies():
    client = ScriptedClient("invariant a", "invariant b")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)
    result = build(client, verifier, rounds=5).run(ONE_LOOP)
    assert result.ok and result.repair_rounds == 1 and len(client.requests) == 2


def test_empty_repair_is_retried_and_then_used():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant a", "I have no idea", "invariant b")
    verifier = ScriptedVerifier(bad, OK)
    result = build(client, verifier, rounds=2).run(ONE_LOOP)
    assert result.ok and result.invariants == (("invariant b",),)
    assert result.repair_rounds == 1 and len(verifier.sources) == 2
    assert "invariant a" in verifier.sources[0]


def test_empty_repairs_keep_the_previous_invariants():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant a", *["no idea"] * 3)
    verifier = ScriptedVerifier(bad)
    result = build(client, verifier, rounds=1).run(ONE_LOOP)
    assert not result.ok and result.invariants == (("invariant a",),)
    assert len(verifier.sources) == 1 and result.attempts[-1].repeated


def test_unchanged_candidate_is_not_verified_again():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant a", "invariant a", "invariant a", "invariant a")
    verifier = ScriptedVerifier(bad)
    result = build(client, verifier, rounds=1).run(ONE_LOOP)
    assert not result.ok and len(verifier.sources) == 1
    assert result.errors == ("program.dfy(6,4): Error: bad",)
    assert [a.repeated for a in result.attempts] == [False, True]


def test_empty_first_generation_still_verifies_and_then_repairs():
    client = ScriptedClient("sorry, no idea", "invariant 0 <= i")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)
    result = build(client, verifier).run(ONE_LOOP)
    assert result.ok and result.invariants == (("invariant 0 <= i",),)
    assert "invariant" not in verifier.sources[0]


def test_every_annotated_loop_gets_its_own_generation_call():
    client = ScriptedClient("invariant 0 <= i", "invariant 0 <= j")
    verifier = ScriptedVerifier(OK)
    result = build(client, verifier).run(TWO_LOOPS)
    assert result.invariants == (("invariant 0 <= i",), ("invariant 0 <= j",))
    assert len(client.requests) == 2
    assert "invariant 0 <= i" in result.source and "invariant 0 <= j" in result.source
    assert "invariant i >= 0" not in result.source and "invariant j >= 0" not in result.source


def test_second_loop_generation_sees_the_first_loops_new_invariants():
    client = ScriptedClient("invariant first_loop_clause", "invariant 0 <= j")
    build(client, ScriptedVerifier(OK)).run(TWO_LOOPS)
    second_prompt = client.requests[1][1].content
    assert "invariant first_loop_clause" in second_prompt
    assert second_prompt.count("<-- THIS LOOP") == 1
    assert "invariant j >= 0" not in second_prompt


def test_first_loop_generation_keeps_the_second_loops_existing_invariants():
    client = ScriptedClient("invariant a", "invariant b")
    build(client, ScriptedVerifier(OK)).run(TWO_LOOPS)
    assert "invariant j >= 0" in client.requests[0][1].content
    assert "invariant i >= 0" not in client.requests[0][1].content


def test_only_the_loop_containing_the_error_is_repaired():
    client = ScriptedClient("invariant a", "invariant b", "invariant fixed")
    first = ScriptedVerifier(OK)
    probe = build(ScriptedClient("invariant a", "invariant b"), first).run(TWO_LOOPS)
    line = line_of(probe.source, "invariant b")
    verifier = ScriptedVerifier(failed(f"program.dfy({line},4): Error: bad"), OK)
    result = build(client, verifier).run(TWO_LOOPS)
    assert result.ok and len(client.requests) == 3
    assert result.invariants == (("invariant a",), ("invariant fixed",))
    assert client.requests[2][1].content.count("<-- THIS LOOP") == 1


def test_error_in_the_first_loop_repairs_only_the_first_loop():
    probe = build(ScriptedClient("invariant a", "invariant b"), ScriptedVerifier(OK)).run(TWO_LOOPS)
    line = line_of(probe.source, "invariant a")
    client = ScriptedClient("invariant a", "invariant b", "invariant fixed")
    verifier = ScriptedVerifier(failed(f"program.dfy({line},4): Error: bad"), OK)
    result = build(client, verifier).run(TWO_LOOPS)
    assert result.invariants == (("invariant fixed",), ("invariant b",))


def test_errors_without_a_location_repair_every_loop():
    client = ScriptedClient("invariant a", "invariant b", "invariant c", "invariant d")
    verifier = ScriptedVerifier(failed("verification timed out after 60 seconds"), OK)
    result = build(client, verifier).run(TWO_LOOPS)
    assert result.invariants == (("invariant c",), ("invariant d",))


def test_progress_is_logged_and_every_verified_candidate_is_handed_over(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    candidates = []
    client = ScriptedClient("invariant a", "invariant b")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)
    build(client, verifier, on_candidate=candidates.append).run(ONE_LOOP)
    messages = [r.getMessage() for r in caplog.records]
    assert candidates == verifier.sources and len(candidates) == 2
    assert any("generating invariants for loop 1/1" in m for m in messages)
    assert any("repair round 1/3" in m for m in messages)
    assert messages.count("verifying") == 2


def test_candidate_is_handed_over_before_verification_runs():
    seen = []

    class Exploding(Verifier):
        calls = 0

        def verify(self, source):
            Exploding.calls += 1
            if Exploding.calls == 1:
                return BASELINE
            raise RuntimeError("dafny died")

    with pytest.raises(RuntimeError):
        build(ScriptedClient("invariant a"), Exploding(), on_candidate=seen.append).run(ONE_LOOP)
    assert len(seen) == 1 and "invariant a" in seen[0]


def test_llm_failure_during_generation_is_recorded_not_raised():
    verifier = ScriptedVerifier()
    result = build(ScriptedClient(LLMUnavailableError("gone")), verifier).run(ONE_LOOP)
    assert not result.ok and result.llm_error == "gone"
    assert result.source is None and result.attempts == () and verifier.sources == []


def test_llm_failure_on_the_second_loop_verifies_nothing():
    client = ScriptedClient("invariant a", LLMUnavailableError("gone"))
    verifier = ScriptedVerifier()
    result = build(client, verifier).run(TWO_LOOPS)
    assert result.llm_error == "gone" and result.attempts == () and verifier.sources == []


def test_llm_failure_during_repair_keeps_the_best_attempt():
    client = ScriptedClient("invariant a", LLMUnavailableError("gone"))
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"))
    result = build(client, verifier).run(ONE_LOOP)
    assert not result.ok and result.llm_error == "gone"
    assert result.invariants == (("invariant a",),) and "invariant a" in result.source
    assert len(result.attempts) == 1 and len(verifier.sources) == 1


def test_model_not_found_still_propagates():
    with pytest.raises(ModelNotFoundError):
        build(ScriptedClient(ModelNotFoundError("nope")), ScriptedVerifier()).run(ONE_LOOP)


def test_faulty_loops_ignores_related_locations_and_picks_the_error_line():
    probe = build(ScriptedClient("invariant a", "invariant b"), ScriptedVerifier(OK)).run(TWO_LOOPS)
    line = line_of(probe.source, "invariant b")
    error = f"program.dfy({line},4): Error: bad\nprogram.dfy(1,1): Related location: spec"
    assert _faulty_loops(probe.source, [error]) == [1]


def test_faulty_loops_collects_distinct_loops_in_order():
    probe = build(ScriptedClient("invariant a", "invariant b"), ScriptedVerifier(OK)).run(TWO_LOOPS)
    errors = [
        f"program.dfy({line_of(probe.source, 'invariant b')},4): Error: x",
        f"program.dfy({line_of(probe.source, 'invariant a')},4): Error: y",
    ]
    assert _faulty_loops(probe.source, errors) == [0, 1]


def test_error_before_the_first_loop_means_every_loop():
    assert _faulty_loops(TWO_LOOPS, ["program.dfy(1,4): Error: pre"]) == [0, 1]


def test_syntax_is_checked_once_on_the_original_source():
    verifier = ScriptedVerifier(OK)
    build(ScriptedClient("invariant a"), verifier).run(ONE_LOOP)
    assert verifier.syntax_sources == [ONE_LOOP]


def test_syntax_errors_stop_the_run_before_any_model_call():
    client = ScriptedClient()
    verifier = ScriptedVerifier(syntax=failed("program.dfy(3,1): Error: bad syntax"))
    with pytest.raises(DafnySyntaxError) as info:
        build(client, verifier).run(ONE_LOOP)
    assert info.value.errors == ("program.dfy(3,1): Error: bad syntax",)
    assert "program.dfy(3,1): Error: bad syntax" in str(info.value)
    assert client.requests == [] and verifier.sources == []


def test_syntax_error_is_a_config_error():
    assert issubclass(DafnySyntaxError, ConfigError)


def test_missing_annotation_is_reported_before_dafny_is_started():
    verifier = ScriptedVerifier()
    with pytest.raises(ConfigError, match="annotation"):
        build(ScriptedClient(), verifier).run("method M() {}\n")
    assert verifier.syntax_sources == []


def test_a_verifier_without_a_syntax_check_is_accepted():
    class Plain(Verifier):
        def verify(self, source):
            return OK

    assert build(ScriptedClient("invariant a"), Plain()).run(ONE_LOOP).ok


def test_baseline_is_the_program_with_annotated_loop_invariants_stripped():
    verifier = ScriptedVerifier(OK)
    build(ScriptedClient("invariant a", "invariant b"), verifier).run(TWO_LOOPS)
    assert "invariant i >= 0" not in verifier.baseline_source
    assert "invariant j >= 0" not in verifier.baseline_source
    assert "while i < a.Length" in verifier.baseline_source


def test_baseline_errors_reach_every_generation_prompt():
    baseline = failed("program.dfy(1,1): Error: postcondition X", "program.dfy(2,2): Error: Y")
    client = ScriptedClient("invariant a", "invariant b")
    build(client, ScriptedVerifier(OK, baseline=baseline)).run(TWO_LOOPS)
    for request in client.requests:
        assert "postcondition X" in request[1].content and "Error: Y" in request[1].content


def test_baseline_errors_are_not_repeated_in_the_repair_prompt():
    client = ScriptedClient("invariant a", "invariant b")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: new problem"), OK)
    build(client, verifier).run(ONE_LOOP)
    assert "postcondition could not be proved" not in client.requests[1][1].content
    assert "new problem" in client.requests[1][1].content


def test_program_that_verifies_without_invariants_skips_the_model():
    client, candidates = ScriptedClient(), []
    verifier = ScriptedVerifier(baseline=OK)
    result = build(client, verifier, on_candidate=candidates.append).run(TWO_LOOPS)
    assert result.ok and result.repair_rounds == 0 and result.errors == ()
    assert result.invariants == ((), ())
    assert client.requests == [] and verifier.sources == []
    assert candidates == [result.source] and "invariant i >= 0" not in result.source


def test_baseline_is_not_written_as_a_candidate_when_the_model_is_needed():
    candidates = []
    build(ScriptedClient("invariant a"), ScriptedVerifier(OK), on_candidate=candidates.append).run(ONE_LOOP)
    assert len(candidates) == 1 and "invariant a" in candidates[0]


def test_syntax_error_is_reported_before_the_baseline_run():
    verifier = ScriptedVerifier(syntax=failed("program.dfy(3,1): Error: bad syntax"))
    with pytest.raises(DafnySyntaxError):
        build(ScriptedClient(), verifier).run(ONE_LOOP)
    assert verifier.baseline_source is None


FORBID_LOOP = """method M(a: array<int>) returns (min: int)
{
  var i := 0;
  // @AI : forbid min
  // @AI : keep the bounds first
  // @AI : Generate Invariant
  while i < a.Length
  {
    i := i + 1;
  }
}
"""


def test_forbidden_variable_invariants_are_dropped_before_verification(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    client = ScriptedClient("invariant min <= 3\ninvariant 0 <= i")
    verifier = ScriptedVerifier(OK)
    result = build(client, verifier).run(FORBID_LOOP)
    messages = [r.getMessage() for r in caplog.records]
    assert result.ok and result.invariants == (("invariant 0 <= i",),)
    assert "min <= 3" not in verifier.sources[0].split("{", 1)[1].split("while")[1]
    assert result.attempts[0].rejected == ("invariant min <= 3  [mentions forbidden `min`]",)
    assert "rules rejected 1 invariant(s)" in messages


def test_a_reply_with_only_forbidden_invariants_leaves_the_loop_bare():
    client = ScriptedClient("invariant min <= 3", "invariant 0 <= i")
    verifier = ScriptedVerifier(failed("program.dfy(8,4): Error: bad"), OK)
    result = build(client, verifier).run(FORBID_LOOP)
    assert verifier.sources[0].count("invariant") == 0
    assert result.ok and result.invariants == (("invariant 0 <= i",),)


def test_forbidden_repairs_are_dropped_and_retried():
    bad = failed("program.dfy(8,4): Error: bad")
    client = ScriptedClient("invariant 0 <= i", "invariant min == 1", "invariant 0 <= i <= a.Length")
    verifier = ScriptedVerifier(bad, OK)
    result = build(client, verifier).run(FORBID_LOOP)
    assert result.ok and result.invariants == (("invariant 0 <= i <= a.Length",),)
    assert "min == 1" in result.attempts[-1].rejected[0]


def test_author_rules_reach_generation_and_repair_prompts():
    client = ScriptedClient("invariant 0 <= i", "invariant 0 <= i <= a.Length")
    verifier = ScriptedVerifier(failed("program.dfy(8,4): Error: bad"), OK)
    build(client, verifier).run(FORBID_LOOP)
    for request in client.requests:
        text = request[1].content
        assert "keep the bounds first" in text and "Never mention these variables" in text
        assert "`min`" in text


def test_rules_are_listed_per_loop_in_the_result():
    source = TWO_LOOPS.replace(
        "  var j := 0;\n  // @AI : Generate Invariant",
        "  var j := 0;\n  // @AI : only use j\n  // @AI : Generate Invariant",
    )
    result = build(ScriptedClient("invariant a", "invariant b"), ScriptedVerifier(OK)).run(source)
    assert result.rules == ((), ("only use j",))


def test_repair_prompt_lists_earlier_failed_invariants_but_not_the_current_one():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant first", "invariant second", "invariant third")
    verifier = ScriptedVerifier(bad, bad, OK)
    build(client, verifier).run(ONE_LOOP)
    second_repair = client.requests[2][1].content
    tried = second_repair.split("already tried")[1]
    assert "invariant first" in tried and "invariant second" not in tried
    assert "already tried" not in client.requests[1][1].content


def test_only_the_last_three_tried_lists_are_shown():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient(*[f"invariant v{i}" for i in range(7)])
    verifier = ScriptedVerifier(*[bad] * 6, OK)
    build(client, verifier, rounds=6).run(ONE_LOOP)
    tried = client.requests[6][1].content.split("already tried")[1]
    assert "invariant v1" not in tried and "invariant v2" in tried and "invariant v4" in tried
    assert "invariant v5" not in tried


def test_a_repeated_answer_is_retried_at_a_higher_temperature(caplog):
    bad = failed("program.dfy(6,4): Error: bad")
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    client = ScriptedClient("invariant a", "invariant a", "invariant b")
    result = build(client, ScriptedVerifier(bad, OK)).run(ONE_LOOP)
    messages = [r.getMessage() for r in caplog.records]
    assert result.ok and result.invariants == (("invariant b",),)
    assert client.temperatures == pytest.approx([0.2, 0.2, 0.5])
    assert any("repeated itself, retrying at temperature 0.5" in m for m in messages)
    assert result.attempts[-1].temperature == pytest.approx(0.5)


def test_temperature_rises_with_each_retry_and_is_capped():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient(*["invariant a"] * 4)
    build(client, ScriptedVerifier(bad), rounds=1).run(ONE_LOOP)
    assert client.temperatures == pytest.approx([0.2, 0.2, 0.5, 0.8])

    probe = ScriptedClient(*["invariant a"] * 4)
    capped = InvariantGenerator(probe, GenParams(model="m", temperature=0.9))
    Pipeline(capped, ScriptedVerifier(bad), 1).run(ONE_LOOP)
    assert probe.temperatures == pytest.approx([0.9, 0.9, 1.0, 1.0])


def test_run_stops_when_the_model_keeps_repeating_itself():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient(*["invariant a"] * 10)
    verifier = ScriptedVerifier(bad)
    result = build(client, verifier, rounds=10).run(ONE_LOOP)
    assert not result.ok and result.repair_rounds == 3
    assert "already-tried invariants 3 times in a row" in result.note
    assert len(verifier.sources) == 1 and len(client.requests) == 10


def test_a_new_answer_resets_the_repeat_counter():
    bad = failed("program.dfy(6,4): Error: bad")
    replies = (
        ["invariant a"] * 4 + ["invariant b"] + ["invariant b"] * 3
        + ["invariant c"] + ["invariant c"] * 3 + ["invariant d"]
    )
    verifier = ScriptedVerifier(bad, bad, bad, OK)
    result = build(ScriptedClient(*replies), verifier, rounds=6).run(ONE_LOOP)
    assert result.ok and result.note is None and result.invariants == (("invariant d",),)


def test_attempt_history_records_stage_temperature_errors_and_programs():
    e1, e2 = failed("program.dfy(6,4): Error: one"), failed("program.dfy(6,4): Error: x", "program.dfy(6,5): Error: y")
    client = ScriptedClient("invariant a", "invariant b", "invariant c")
    result = build(client, ScriptedVerifier(e2, e1, OK)).run(ONE_LOOP)
    first, second, third = result.attempts
    assert [a.number for a in result.attempts] == [1, 2, 3]
    assert [a.stage for a in result.attempts] == ["generation", "repair 1", "repair 2"]
    assert [len(a.errors) for a in result.attempts] == [2, 1, 0]
    assert [a.ok for a in result.attempts] == [False, False, True]
    assert first.invariants == (("invariant a",),) and third.invariants == (("invariant c",),)
    assert all(a.temperature == pytest.approx(0.2) for a in result.attempts)
    assert "invariant b" in second.source and third.source == result.source


def test_result_carries_baseline_errors_and_rules():
    baseline = failed("program.dfy(1,1): Error: base")
    result = build(ScriptedClient("invariant a"), ScriptedVerifier(OK, baseline=baseline)).run(ONE_LOOP)
    assert result.baseline_errors == ("program.dfy(1,1): Error: base",)
    assert result.rules == ((),)


def test_the_closest_attempt_is_reported_when_nothing_verifies():
    three = failed(*[f"program.dfy(6,{c}): Error: e" for c in (1, 2, 3)])
    one = failed("program.dfy(6,1): Error: e")
    two = failed("program.dfy(6,1): Error: e", "program.dfy(6,2): Error: e")
    client = ScriptedClient("invariant a", "invariant b", "invariant c")
    result = build(client, ScriptedVerifier(three, one, two), rounds=2).run(ONE_LOOP)
    assert not result.ok and result.errors == one.errors
    assert result.invariants == (("invariant b",),) and "invariant b" in result.source


def test_equally_bad_attempts_prefer_the_latest():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant a", "invariant b")
    result = build(client, ScriptedVerifier(bad, bad), rounds=1).run(ONE_LOOP)
    assert result.invariants == (("invariant b",),)


def test_a_verified_attempt_wins_over_fewer_errors_elsewhere():
    client = ScriptedClient("invariant a", "invariant b")
    result = build(client, ScriptedVerifier(failed("program.dfy(6,1): Error: e"), OK)).run(ONE_LOOP)
    assert result.ok and result.invariants == (("invariant b",),)


class Ticker:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TimedClient(ScriptedClient):
    def __init__(self, ticker, seconds, *replies):
        super().__init__(*replies)
        self._ticker, self._seconds = ticker, seconds

    def complete(self, messages, params):
        self._ticker.now += self._seconds
        return super().complete(messages, params)


class TimedVerifier(ScriptedVerifier):
    def __init__(self, ticker, *results, **kwargs):
        super().__init__(*results, **kwargs)
        self._ticker = ticker

    def check_syntax(self, source):
        self._ticker.now += 1
        return super().check_syntax(source)

    def verify(self, source):
        self._ticker.now += 5
        return super().verify(source)


def timed_pipeline(ticker, client, verifier, rounds=3):
    generator = InvariantGenerator(client, GenParams(model="m"))
    return Pipeline(generator, verifier, rounds, clock=ticker)


def test_total_model_and_dafny_times_are_summed():
    ticker = Ticker()
    client = TimedClient(ticker, 100, "invariant a", "invariant b")
    verifier = TimedVerifier(ticker, failed("program.dfy(6,4): Error: bad"), OK)
    result = timed_pipeline(ticker, client, verifier).run(ONE_LOOP)
    assert result.model_seconds == 200 and result.dafny_seconds == 1 + 5 + 5 + 5
    assert result.total_seconds == 216


def test_each_attempt_knows_its_own_model_and_dafny_time():
    ticker = Ticker()
    client = TimedClient(ticker, 100, "invariant a", "invariant b")
    verifier = TimedVerifier(ticker, failed("program.dfy(6,4): Error: bad"), OK)
    first, second = timed_pipeline(ticker, client, verifier).run(ONE_LOOP).attempts
    assert (first.model_seconds, first.dafny_seconds) == (100, 5)
    assert (second.model_seconds, second.dafny_seconds) == (100, 5)


def test_retries_inside_a_round_all_count_towards_that_attempt():
    ticker = Ticker()
    client = TimedClient(ticker, 10, "invariant a", "invariant a", "invariant b")
    verifier = TimedVerifier(ticker, failed("program.dfy(6,4): Error: bad"), OK)
    result = timed_pipeline(ticker, client, verifier).run(ONE_LOOP)
    assert [a.model_seconds for a in result.attempts] == [10, 20]


def test_a_repeated_program_costs_no_dafny_time():
    ticker = Ticker()
    client = TimedClient(ticker, 10, *["invariant a"] * 4)
    verifier = TimedVerifier(ticker, failed("program.dfy(6,4): Error: bad"))
    result = timed_pipeline(ticker, client, verifier, rounds=1).run(ONE_LOOP)
    assert result.attempts[-1].repeated and result.attempts[-1].dafny_seconds == 0
    assert result.attempts[-1].model_seconds == 30


def test_a_failed_model_request_still_counts_its_time():
    ticker = Ticker()
    client = TimedClient(ticker, 300, LLMUnavailableError("read timed out"))
    result = timed_pipeline(ticker, client, TimedVerifier(ticker)).run(ONE_LOOP)
    assert result.llm_error == "read timed out" and result.model_seconds == 300
    assert result.total_seconds == 1 + 5 + 300


def test_a_program_that_needs_no_invariants_reports_its_time():
    ticker = Ticker()
    result = timed_pipeline(ticker, TimedClient(ticker, 1), TimedVerifier(ticker, baseline=OK)).run(ONE_LOOP)
    assert result.model_seconds == 0 and result.dafny_seconds == 6 and result.total_seconds == 6


def test_log_lines_show_formatted_durations(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    ticker = Ticker()
    client = TimedClient(ticker, 100, "invariant a")
    timed_pipeline(ticker, client, TimedVerifier(ticker, OK)).run(ONE_LOOP)
    messages = [r.getMessage() for r in caplog.records]
    assert "syntax check passed in 1.0 s" in messages
    assert "without invariants Dafny reports 1 error(s) in 5.0 s" in messages
    assert "loop 1/1: the model wrote 1 invariant(s) in 1 min 40 s" in messages
    assert "Dafny finished in 5.0 s: verified" in messages
    assert "finished in 1 min 51 s (model 1 min 40 s, Dafny 11.0 s)" in messages


def test_debug_log_has_the_model_output(caplog):
    caplog.set_level(logging.DEBUG, logger="dafny_invariant")
    build(ScriptedClient("invariant a"), ScriptedVerifier(OK)).run(ONE_LOOP)
    assert "invariants for loop 1: ['invariant a']" in [r.getMessage() for r in caplog.records]


def test_a_failed_model_request_is_logged_as_an_error(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    build(ScriptedClient(LLMUnavailableError("gone")), ScriptedVerifier()).run(ONE_LOOP)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == ["the model request failed: gone"]


PLAIN_HINT = """method M(a: array<int>) returns (min: int)
{
  var i := 0;
  // @AI : Generate Invariant
  // @AI : Using min is forbidden
  while i < a.Length
  {
    i := i + 1;
  }
}
"""


def test_a_prohibition_written_in_plain_words_is_enforced():
    client = ScriptedClient("invariant min in a[..]\ninvariant 0 <= i <= a.Length")
    verifier = ScriptedVerifier(OK)
    result = build(client, verifier).run(PLAIN_HINT)
    assert result.invariants == (("invariant 0 <= i <= a.Length",),)
    assert "min in a[..]" not in verifier.sources[0].split("while")[1]
    assert result.attempts[0].rejected == ("invariant min in a[..]  [mentions forbidden `min`]",)


def test_the_run_says_how_it_understood_the_hint(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    build(ScriptedClient("invariant 0 <= i"), ScriptedVerifier(OK)).run(PLAIN_HINT)
    messages = [r.getMessage() for r in caplog.records]
    assert "loop 1: understood 'Using min is forbidden' as: forbid min" in messages
    assert "loop 1: rule: Using min is forbidden" in messages
    assert "loop 1: rule: Never mention these variables in an invariant: `min`" in messages


def test_discarded_invariants_are_shown_to_the_model_in_the_next_repair():
    bad = failed("program.dfy(8,4): Error: bad")
    client = ScriptedClient("invariant min in a[..]\ninvariant 0 <= i", "invariant 0 <= i <= a.Length")
    build(client, ScriptedVerifier(bad, OK)).run(PLAIN_HINT)
    repair_prompt = client.requests[1][1].content
    assert "discarded because they break the author's rules" in repair_prompt
    assert "invariant min in a[..]  [mentions forbidden `min`]" in repair_prompt


def test_only_the_latest_rejections_are_shown():
    bad = failed("program.dfy(8,4): Error: bad")
    client = ScriptedClient(
        "invariant min in a[..]\ninvariant 0 <= i",
        "invariant 0 <= i <= a.Length",
        "invariant 0 <= i <= a.Length && true",
    )
    build(client, ScriptedVerifier(bad, bad, OK)).run(PLAIN_HINT)
    assert "discarded" in client.requests[1][1].content
    assert "discarded" not in client.requests[2][1].content


def test_a_reply_that_echoes_the_annotation_does_not_break_the_run():
    reply = (
        "invariant r == a[0]\n"
        "invariant forall k :: 0 <= k < i ==> r <= a[k]\n"
        "// @AI : Generate Invariant\n"
        "invariant r <= a[i]"
    )
    verifier = ScriptedVerifier(OK)
    result = build(ScriptedClient(reply), verifier).run(ONE_LOOP)
    assert result.ok and len(find_annotated(verifier.sources[0])) == 1
    assert result.invariants[0][1] == "invariant forall k :: 0 <= k < i ==> r <= a[k]"


def test_an_explicit_forbid_is_logged_as_a_rule_but_not_as_understood(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    build(ScriptedClient("invariant 0 <= i"), ScriptedVerifier(OK)).run(FORBID_LOOP)
    messages = [r.getMessage() for r in caplog.records]
    assert not any("understood" in m for m in messages)
    assert "loop 1: rule: keep the bounds first" in messages


def with_usage(client, usage, finish=None):
    client.usage, client.finish_reason = usage, finish
    return client


def test_usage_is_added_up_per_attempt_and_in_total():
    client = with_usage(ScriptedClient("invariant a", "invariant b"), Usage(100, 40, 30))
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)
    result = build(client, verifier).run(ONE_LOOP)
    first, second = result.attempts
    assert first.usage == Usage(100, 40, 30) and second.usage == Usage(100, 40, 30)
    assert result.usage == Usage(200, 80, 60)
    assert result.usage.answer_tokens == 20 and result.usage.total_tokens == 280


def test_retries_inside_a_round_all_count_towards_that_attempt_tokens():
    client = with_usage(ScriptedClient("invariant a", "invariant a", "invariant b"), Usage(10, 5))
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)
    result = build(client, verifier).run(ONE_LOOP)
    assert [a.usage.completion_tokens for a in result.attempts] == [5, 10]
    assert result.usage.completion_tokens == 15


def test_a_program_that_needs_no_invariants_uses_no_tokens():
    result = build(with_usage(ScriptedClient(), Usage(9, 9)), ScriptedVerifier(baseline=OK)).run(ONE_LOOP)
    assert result.usage == Usage()


def test_every_request_logs_its_tokens(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    client = with_usage(ScriptedClient("invariant a", "invariant b"), Usage(812, 1299, 1204), "stop")
    build(client, ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)).run(ONE_LOOP)
    messages = [r.getMessage() for r in caplog.records]
    expected = "prompt 812, answer 95, thinking 1204, total 2111"
    assert any(m.startswith(f"loop 1/1: tokens: {expected}") for m in messages)
    assert any(m.startswith(f"loop 1: tokens: {expected}") for m in messages)
    assert "tokens in total: prompt 1624, answer 190, thinking 2408, total 4222" in messages


def test_tokens_per_second_use_the_model_time(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    ticker = Ticker()
    client = with_usage(TimedClient(ticker, 10, "invariant a"), Usage(50, 150))
    timed_pipeline(ticker, client, TimedVerifier(ticker, OK)).run(ONE_LOOP)
    assert "loop 1/1: tokens: prompt 50, answer 150, total 200, 15.0 generated tok/s" in [
        r.getMessage() for r in caplog.records
    ]


def test_estimated_thinking_is_marked_in_the_log(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    client = with_usage(ScriptedClient("invariant a"), Usage(5, 100, 60, estimated=True))
    build(client, ScriptedVerifier(OK)).run(ONE_LOOP)
    assert any("thinking 60 (estimated)" in r.getMessage() for r in caplog.records)


def test_a_reply_that_hit_the_token_limit_warns_and_is_counted(caplog):
    caplog.set_level(logging.INFO, logger="dafny_invariant")
    client = with_usage(ScriptedClient("invariant a", "invariant b"), Usage(1, 2), "length")
    result = build(client, ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)).run(ONE_LOOP)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2 and "--max-tokens" in warnings[0].getMessage()
    assert result.truncated_replies == 2
    assert any(r.getMessage().endswith("stopped by the token limit") for r in caplog.records)


def test_normal_replies_are_not_counted_as_truncated(caplog):
    client = with_usage(ScriptedClient("invariant a"), Usage(1, 2), "stop")
    assert build(client, ScriptedVerifier(OK)).run(ONE_LOOP).truncated_replies == 0
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
