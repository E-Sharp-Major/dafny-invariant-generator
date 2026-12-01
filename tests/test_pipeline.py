import pytest

from application.generator import InvariantGenerator
from application.pipeline import Pipeline, _faulty_loops
from application.ports import LLMClient, Verifier
from domain import ConfigError, DafnySyntaxError, GenParams, LLMUnavailableError, VerificationResult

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
        self.requests = []

    @classmethod
    def from_config(cls, cfg):
        return cls()

    def complete(self, messages, params):
        self.requests.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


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


def test_empty_repair_keeps_the_previous_invariants():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant a", "I have no idea", "invariant b")
    verifier = ScriptedVerifier(bad, OK)
    result = build(client, verifier, rounds=2).run(ONE_LOOP)
    assert result.ok and result.invariants == (("invariant b",),)
    assert result.repair_rounds == 2 and len(verifier.sources) == 2
    assert "invariant a" in verifier.sources[0]


def test_unchanged_candidate_is_not_verified_again():
    bad = failed("program.dfy(6,4): Error: bad")
    client = ScriptedClient("invariant a", "invariant a")
    verifier = ScriptedVerifier(bad)
    result = build(client, verifier, rounds=1).run(ONE_LOOP)
    assert not result.ok and len(verifier.sources) == 1
    assert result.errors == ("program.dfy(6,4): Error: bad",)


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


def test_hooks_see_progress_and_every_verified_candidate():
    messages, candidates = [], []
    client = ScriptedClient("invariant a", "invariant b")
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"), OK)
    build(client, verifier, progress=messages.append, on_candidate=candidates.append).run(ONE_LOOP)
    assert candidates == verifier.sources and len(candidates) == 2
    assert any("generating" in m for m in messages)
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


def test_llm_errors_propagate():
    client = ScriptedClient(LLMUnavailableError("gone"))
    with pytest.raises(LLMUnavailableError):
        build(client, ScriptedVerifier()).run(ONE_LOOP)


def test_llm_error_during_repair_propagates():
    client = ScriptedClient("invariant a", LLMUnavailableError("gone"))
    verifier = ScriptedVerifier(failed("program.dfy(6,4): Error: bad"))
    with pytest.raises(LLMUnavailableError):
        build(client, verifier).run(ONE_LOOP)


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
