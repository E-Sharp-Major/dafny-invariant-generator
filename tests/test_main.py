import sys
from pathlib import Path

import pytest

from application.ports import LLMClient
from domain import LLMUnavailableError
from invariant_generator.main import main

PROGRAM = """method M(a: array<int>)
{
  var i := 0;
  // @AI : Generate Invariant
  while i < a.Length
  {
    i := i + 1;
  }
}
"""
VERIFIED = "Dafny program verifier finished with 1 verified, 0 errors\n"
FAILED = (
    "program.dfy(5,2): Error: a loop invariant could not be maintained\n"
    "Dafny program verifier finished with 0 verified, 1 error\n"
)


class FakeClient(LLMClient, name="fake-main"):
    calls: list = []
    replies: list = []
    error: Exception | None = None

    @classmethod
    def from_config(cls, cfg):
        return cls()

    def complete(self, messages, params):
        FakeClient.calls.append((list(messages), params))
        if FakeClient.error is not None:
            raise FakeClient.error
        index = min(len(FakeClient.calls) - 1, len(FakeClient.replies) - 1)
        return FakeClient.replies[index]


@pytest.fixture(autouse=True)
def use_fake_provider(monkeypatch):
    FakeClient.calls = []
    FakeClient.replies = ["invariant 0 <= i"]
    FakeClient.error = None
    monkeypatch.setenv("DAFNY_INVARIANT_PROVIDER", "fake-main")


@pytest.fixture
def program(dfy_file):
    dfy_file.write_text(PROGRAM, encoding="utf-8")
    return dfy_file


@pytest.fixture
def output(program):
    return program.with_name("program.inv.dfy")


@pytest.fixture
def dafny_for(fake_dafny):
    """Fake Dafny whose `resolve` always passes and whose `verify` prints the given output"""

    def make(output, code=0, resolve=None):
        resolve_code, resolve_output = resolve if resolve else (0, "")
        body = (
            "import sys, pathlib\n"
            "if sys.argv[1] == 'resolve':\n"
            f"    sys.stdout.write({resolve_output!r}); sys.exit({resolve_code})\n"
            "src = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8')\n"
            "if 'invariant' not in src:\n"
            f"    sys.stdout.write({FAILED!r}); sys.exit(4)\n"
            f"sys.stdout.write({output!r}); sys.exit({code})\n"
        )
        return fake_dafny(body=body)

    return make


def run(program, dafny, *extra):
    return main([str(program), "-m", "m1", "--dafny-path", dafny, *extra])


def test_verified_program_returns_zero_and_writes_the_default_output(
    program, output, dafny_for, capsys
):
    assert run(program, dafny_for(VERIFIED)) == 0
    assert "invariant 0 <= i" in output.read_text(encoding="utf-8")
    assert f"verified after 0 repair rounds: {output}" in capsys.readouterr().out


def test_the_input_file_is_never_modified(program, dafny_for):
    run(program, dafny_for(VERIFIED))
    assert program.read_text(encoding="utf-8") == PROGRAM


def test_explicit_output_path_is_used(program, dafny_for, tmp_path):
    target = tmp_path / "result.dfy"
    assert run(program, dafny_for(VERIFIED), "-o", str(target)) == 0
    assert "invariant 0 <= i" in target.read_text(encoding="utf-8")


def test_unverified_program_returns_one_prints_dafny_errors_and_keeps_the_attempt(
    program, output, dafny_for, capsys
):
    assert run(program, dafny_for(FAILED, 4), "--max-repair-iterations", "0") == 1
    captured = capsys.readouterr()
    assert "not verified after 0 repair rounds" in captured.err
    assert "a loop invariant could not be maintained" in captured.err
    assert captured.out == ""
    assert "invariant 0 <= i" in output.read_text(encoding="utf-8")


def test_repair_rounds_are_limited_by_the_flag(program, dafny_for, capsys):
    FakeClient.replies = ["invariant a", "invariant b", "invariant c", "invariant d"]
    dafny = dafny_for(FAILED, 4)
    assert run(program, dafny, "--max-repair-iterations", "2") == 1
    assert len(FakeClient.calls) == 3
    assert "not verified after 2 repair rounds" in capsys.readouterr().err


def test_repair_that_fixes_the_program_returns_zero(program, output, fake_dafny):
    body = (
        "import sys, pathlib\n"
        "if sys.argv[1] == 'resolve':\n"
        "    sys.exit(0)\n"
        "src = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8')\n"
        "if 'invariant fixed' in src:\n"
        f"    sys.stdout.write({VERIFIED!r}); sys.exit(0)\n"
        f"sys.stdout.write({FAILED!r}); sys.exit(4)\n"
    )
    FakeClient.replies = ["invariant broken", "invariant fixed"]
    assert run(program, fake_dafny(body=body)) == 0
    assert "invariant fixed" in output.read_text(encoding="utf-8")


def test_annotation_is_required(dfy_file, dafny_for, capsys):
    dfy_file.write_text("method M() {}\n", encoding="utf-8")
    assert run(dfy_file, dafny_for(VERIFIED)) == 2
    assert "no `// @AI : Generate Invariant` annotation" in capsys.readouterr().err
    assert FakeClient.calls == []
    assert not dfy_file.with_name("program.inv.dfy").exists()


def test_prompt_contains_the_program_and_the_loop_marker(program, dafny_for):
    run(program, dafny_for(VERIFIED))
    (messages, _), = FakeClient.calls
    assert [m.role for m in messages] == ["system", "user"]
    assert "while i < a.Length" in messages[1].content
    assert "<-- THIS LOOP" in messages[1].content


def test_generation_parameters_come_from_settings(program, dafny_for):
    main([str(program), "-m", "qwen/qwen3-4b-thinking-2507", "--ttl", "0",
          "--dafny-path", dafny_for(VERIFIED)])
    (_, params), = FakeClient.calls
    assert params.model == "qwen/qwen3-4b-thinking-2507"
    assert params.ttl == 0 and params.temperature == 0.2


def test_works_with_non_ascii_source(dfy_file, output, dafny_for):
    dfy_file.write_text("// перевірка\n" + PROGRAM, encoding="utf-8")
    assert run(dfy_file, dafny_for(VERIFIED)) == 0
    assert "перевірка" in output.read_text(encoding="utf-8")


def test_progress_goes_to_stderr(program, dafny_for, capsys):
    run(program, dafny_for(VERIFIED))
    err = capsys.readouterr().err
    assert "generating invariants for loop 1/1" in err and "verifying" in err


def test_output_equal_to_input_returns_2(program, dafny_for, capsys):
    assert run(program, dafny_for(VERIFIED), "-o", str(program)) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and "output path" in captured.err
    assert FakeClient.calls == []


def test_unknown_provider_returns_2(program, dafny_for, monkeypatch, capsys):
    monkeypatch.setenv("DAFNY_INVARIANT_PROVIDER", "nope")
    assert run(program, dafny_for(VERIFIED)) == 2
    assert "unknown provider 'nope'" in capsys.readouterr().err


def test_llm_failure_returns_3(program, dafny_for, capsys):
    FakeClient.error = LLMUnavailableError("server went away")
    assert run(program, dafny_for(VERIFIED)) == 3
    assert capsys.readouterr().err.endswith("error: server went away\n")


def test_missing_dafny_returns_3_before_the_model_is_called(program, output, capsys):
    assert main([str(program), "-m", "m", "--dafny-path", "no-such-dafny-binary"]) == 3
    assert "error: " in capsys.readouterr().err
    assert FakeClient.calls == [] and not output.exists()


def test_program_with_syntax_errors_returns_2_before_the_model_is_called(
    program, output, dafny_for, capsys
):
    resolve = (2, "program.dfy(4,6): Error: invalid NameSegment\n1 parse errors detected in program.dfy\n")
    assert run(program, dafny_for(VERIFIED, resolve=resolve)) == 2
    err = capsys.readouterr().err
    assert "error: the program does not parse or type-check" in err
    assert "program.dfy(4,6): Error: invalid NameSegment" in err
    assert FakeClient.calls == [] and not output.exists()


def test_unreadable_input_returns_3_without_calling_the_model(program, dafny_for, monkeypatch, capsys):
    original = Path.read_text

    def read_text(self, *args, **kwargs):
        if self == program:
            raise OSError("denied")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert run(program, dafny_for(VERIFIED)) == 3
    assert "cannot read" in capsys.readouterr().err
    assert FakeClient.calls == []


def test_unwritable_output_returns_3(program, dafny_for, tmp_path, capsys):
    target = tmp_path / "missing-dir" / "out.dfy"
    assert run(program, dafny_for(VERIFIED), "-o", str(target)) == 3
    assert "cannot write" in capsys.readouterr().err


def test_usage_errors_exit_with_2_before_anything_runs(program):
    with pytest.raises(SystemExit) as exit_info:
        main([str(program)])
    assert exit_info.value.code == 2
    assert FakeClient.calls == []


def test_uses_sys_argv_when_called_without_arguments(program, dafny_for, monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["dafny-invariant", str(program), "-m", "from-argv", "--dafny-path", dafny_for(VERIFIED)],
    )
    assert main() == 0
    assert FakeClient.calls[0][1].model == "from-argv"


def test_program_that_already_verifies_skips_the_model(program, output, fake_dafny, capsys):
    body = (
        "import sys\n"
        "if sys.argv[1] == 'resolve': sys.exit(0)\n"
        f"sys.stdout.write({VERIFIED!r})\n"
    )
    assert run(program, fake_dafny(body=body)) == 0
    assert FakeClient.calls == []
    assert "invariant" not in output.read_text(encoding="utf-8")
    assert "already verifies" in capsys.readouterr().err


def test_baseline_dafny_errors_are_sent_to_the_model(program, dafny_for):
    run(program, dafny_for(VERIFIED))
    prompt = FakeClient.calls[0][0][1].content
    assert "a loop invariant could not be maintained" in prompt
