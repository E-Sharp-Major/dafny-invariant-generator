import pytest

from adapters.dafny.dafny_cli_verifier import DafnyCliVerifier
from domain import DafnyNotFoundError, InfrastructureError

PATH = "C:/Users/Artur/OneDrive - Факультет/Предметы/КД/test.dfy"

SUCCESS = "\nDafny program verifier finished with 2 verified, 0 errors\n"

PARSE_ERROR = f"""{PATH}(15,8): Error: invalid NameSegment
   |
15 |       r = a[i];
   |         ^

1 parse errors detected in test.dfy
"""

VERIFY_ERROR = f"""Prover error: Model parsing error: Invalid model: invalid element name 0.0, at line 224 (  0.0)

Prover error: Could not parse any models

{PATH}(17,2): Error: a postcondition could not be proved on this return path
   |
17 |   return (r);
   |   ^^^^^^^^^^^

{PATH}(3,14): Related location: this is the postcondition that could not be proved
  |
3 |   ensures min in a[..]
  |               ^^

{PATH}(17,2): Error: a postcondition could not be proved on this return path
   |
17 |   return (r);
   |   ^^^^^^^^^^^

{PATH}(4,10): Related location: this is the postcondition that could not be proved
  |
4 |   ensures forall i :: 0 <= i < a.Length ==> min <= a[i]
  |           ^^^^^^

Dafny program verifier finished with 1 verified, 2 errors
"""


@pytest.fixture
def verify(fake_dafny):
    def run(source="src", **fake_kwargs):
        return DafnyCliVerifier(fake_dafny(**fake_kwargs), timeout=20).verify(source)

    return run


def test_success(verify):
    result = verify(output=SUCCESS)
    assert result.ok and result.errors == ()


def test_success_with_one_verified_item(verify):
    assert verify(output="Dafny program verifier finished with 1 verified, 0 errors\n").ok


def test_parse_error_is_cleaned(verify):
    result = verify(output=PARSE_ERROR, code=2)
    assert not result.ok and len(result.errors) == 1
    block = result.errors[0]
    assert block.splitlines()[0] == "program.dfy(15,8): Error: invalid NameSegment"
    assert "r = a[i];" in block
    assert "Users" not in block and "parse errors detected" not in block


def test_verification_errors_keep_related_locations(verify):
    result = verify(output=VERIFY_ERROR, code=4)
    assert not result.ok and len(result.errors) == 2
    assert "Related location: this is the postcondition" in result.errors[0]
    assert "ensures min in a[..]" in result.errors[0]
    assert "ensures forall" in result.errors[1]


def test_prover_noise_path_and_summary_are_removed(verify):
    joined = "\n".join(verify(output=VERIFY_ERROR, code=4).errors)
    assert "Prover error" not in joined
    assert "Users" not in joined and "Факультет" not in joined
    assert "finished with" not in joined


def test_caret_lines_are_kept_when_present(verify):
    block = verify(output=PARSE_ERROR, code=2).errors[0]
    assert block.splitlines()[-1].strip() == "|         ^"


def test_warnings_do_not_become_errors(verify):
    output = f"{PATH}(1,1): Warning: something minor\n" + SUCCESS
    assert verify(output=output).ok


def test_warning_followed_by_error_keeps_only_the_error(verify):
    output = (
        f"{PATH}(1,1): Warning: something minor\n   |\n1 | x\n\n"
        f"{PATH}(2,3): Error: bad\n"
        "Dafny program verifier finished with 0 verified, 1 error\n"
    )
    result = verify(output=output, code=4)
    assert len(result.errors) == 1 and result.errors[0].startswith("program.dfy(2,3): Error: bad")


def test_zero_exit_without_summary_is_not_ok(verify):
    result = verify(output="something unexpected\n", code=0)
    assert not result.ok and "something unexpected" in result.errors[0]


def test_nonzero_exit_with_success_text_is_not_ok(verify):
    assert not verify(output=SUCCESS, code=3).ok


def test_success_summary_with_error_blocks_is_not_ok(verify):
    output = f"{PATH}(1,1): Error: oops\n" + SUCCESS
    assert not verify(output=output, code=0).ok


def test_unknown_failure_output_falls_back_to_the_tail(verify):
    result = verify(output="".join(f"line {i}\n" for i in range(40)), code=2)
    assert not result.ok and len(result.errors) == 1
    lines = result.errors[0].splitlines()
    assert len(lines) == 15 and lines[-1] == "line 39"


def test_failure_without_any_output(verify):
    assert verify(output="", code=2).errors == ("Dafny produced no output",)


def test_source_is_written_to_program_dfy_as_utf8(fake_dafny):
    body = (
        "import sys, pathlib\n"
        "p = pathlib.Path(sys.argv[2])\n"
        "ok = (sys.argv[1] == 'verify' and p.name == 'program.dfy'\n"
        "      and p.read_text(encoding='utf-8') == 'метод SRC')\n"
        "print('Dafny program verifier finished with 1 verified, 0 errors' if ok else 'bad')\n"
        "sys.exit(0 if ok else 9)\n"
    )
    assert DafnyCliVerifier(fake_dafny(body=body), timeout=20).verify("метод SRC").ok


def test_temp_directory_is_removed(fake_dafny, tmp_path):
    marker = tmp_path / "seen_path.txt"
    body = (
        "import sys, pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text(sys.argv[2])\n"
        "print('Dafny program verifier finished with 1 verified, 0 errors')\n"
    )
    DafnyCliVerifier(fake_dafny(body=body), timeout=20).verify("src")
    from pathlib import Path

    assert not Path(marker.read_text()).parent.exists()


def test_timeout_is_a_failed_attempt_and_returns_quickly(fake_dafny):
    import time

    slow = DafnyCliVerifier(fake_dafny(sleep=30), timeout=0.5)
    start = time.monotonic()
    result = slow.verify("src")
    assert time.monotonic() - start < 10
    assert not result.ok and "timed out after 0.5 seconds" in result.errors[0]


def test_missing_executable(tmp_path):
    with pytest.raises(DafnyNotFoundError, match="cannot start Dafny"):
        DafnyCliVerifier(str(tmp_path / "nope.exe"), timeout=5).verify("src")


def test_prover_noise_after_an_error_is_not_attached_to_it(verify):
    output = (
        f"{PATH}(3,1): Error: first\n   |\n3 | x\n"
        "Prover error: Could not parse any models\n"
        f"{PATH}(5,1): Error: second\n"
        "Dafny program verifier finished with 0 verified, 2 errors\n"
    )
    first, second = verify(output=output, code=4).errors
    assert "Prover error" not in first and "Prover error" not in second


def test_fallback_tail_skips_prover_noise(verify):
    result = verify(output="Prover error: noise\nreal problem\n", code=2)
    assert result.errors == ("real problem",)


@pytest.fixture
def check(fake_dafny):
    def run(source="src", timeout=20, **fake_kwargs):
        return DafnyCliVerifier(fake_dafny(**fake_kwargs), timeout=timeout).check_syntax(source)

    return run


def test_check_syntax_passes_when_resolve_exits_zero(check):
    result = check(output="")
    assert result.ok and result.errors == ()


def test_check_syntax_runs_resolve_not_verify_on_program_dfy(fake_dafny):
    body = (
        "import sys, pathlib\n"
        "p = pathlib.Path(sys.argv[2])\n"
        "ok = (sys.argv[1] == 'resolve' and p.name == 'program.dfy'\n"
        "      and p.read_text(encoding='utf-8') == 'метод SRC')\n"
        "sys.exit(0 if ok else 9)\n"
    )
    assert DafnyCliVerifier(fake_dafny(body=body), timeout=20).check_syntax("метод SRC").ok


def test_check_syntax_reports_cleaned_parse_errors(check):
    result = check(output=PARSE_ERROR, code=2)
    assert not result.ok and len(result.errors) == 1
    assert result.errors[0].splitlines()[0] == "program.dfy(15,8): Error: invalid NameSegment"
    assert "parse errors detected" not in result.errors[0] and "Users" not in result.errors[0]


def test_check_syntax_falls_back_to_the_output_tail(check):
    result = check(output="something odd happened\n", code=1)
    assert not result.ok and result.errors == ("something odd happened",)


def test_check_syntax_timeout_is_an_infrastructure_error(check):
    with pytest.raises(InfrastructureError, match="dafny resolve timed out after 0.5 seconds"):
        check(sleep=10, timeout=0.5)


def test_check_syntax_missing_executable(tmp_path):
    with pytest.raises(DafnyNotFoundError):
        DafnyCliVerifier(str(tmp_path / "nope"), timeout=5).check_syntax("src")


def test_the_default_port_check_accepts_everything():
    from application.ports import Verifier

    class Plain(Verifier):
        def verify(self, source):
            raise AssertionError("must not be called")

    assert Plain().check_syntax("anything").ok
