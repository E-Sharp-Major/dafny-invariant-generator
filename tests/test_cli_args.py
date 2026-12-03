import sys
from pathlib import Path

import pytest

from cli.args import CliArgs, build_parser, parse_args

def test_minimal_invocation_leaves_optionals_unset(dfy_file):
    args = parse_args([str(dfy_file), "-m", "qwen"])
    assert args == CliArgs(path=dfy_file, model="qwen")
    assert args.output is None and args.ttl is None and args.timeout is None

def test_all_options(dfy_file, tmp_path):
    out = tmp_path / "result.dfy"
    args = parse_args([
        str(dfy_file), "--model", "m", "--output", str(out),
        "--base-url", "http://h:1/v1", "--max-repair-iterations", "5",
        "--dafny-path", "D:/dafny/Dafny.exe", "--timeout", "30.5", "--ttl", "60",
    ])
    assert args.output == out
    assert args.base_url == "http://h:1/v1"
    assert args.max_repair_iterations == 5
    assert args.dafny_path == "D:/dafny/Dafny.exe"
    assert args.timeout == 30.5
    assert args.ttl == 60

def test_short_flags(dfy_file, tmp_path):
    out = tmp_path / "o.dfy"
    args = parse_args([str(dfy_file), "-m", "m", "-o", str(out)])
    assert args.model == "m" and args.output == out


def test_zero_is_accepted_for_ttl_and_repair_iterations(dfy_file):
    args = parse_args([str(dfy_file), "-m", "m", "--ttl", "0", "--max-repair-iterations", "0"])
    assert args.ttl == 0 and args.max_repair_iterations == 0


def test_model_value_is_stripped(dfy_file):
    assert parse_args([str(dfy_file), "-m", "  qwen  "]).model == "qwen"


def test_path_is_a_path_object(dfy_file):
    assert isinstance(parse_args([str(dfy_file), "-m", "m"]).path, Path)


def test_uppercase_extension_is_accepted(tmp_path):
    path = tmp_path / "A.DFY"
    path.write_text("")
    assert parse_args([str(path), "-m", "m"]).path == path


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--ttl", "-1"], "must be >= 0"),
        (["--ttl", "abc"], "not an integer"),
        (["--ttl", "1.5"], "not an integer"),
        (["--max-repair-iterations", "-2"], "must be >= 0"),
        (["--timeout", "0"], "must be > 0"),
        (["--timeout", "-3"], "must be > 0"),
        (["--timeout", "soon"], "not a number"),
        (["-m", "   "], "must not be empty"),
    ],
)
def test_invalid_values_exit_with_code_2(dfy_file, capsys, extra, message):
    argv = [str(dfy_file), "-m", "m", *extra]
    with pytest.raises(SystemExit) as exit_info:
        parse_args(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_missing_model_exits_with_code_2(dfy_file, capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse_args([str(dfy_file)])
    assert exit_info.value.code == 2
    assert "--model" in capsys.readouterr().err


def test_missing_path_exits_with_code_2(capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse_args(["-m", "m"])
    assert exit_info.value.code == 2


def test_wrong_extension_is_rejected(tmp_path, capsys):
    path = tmp_path / "program.txt"
    path.write_text("")
    with pytest.raises(SystemExit):
        parse_args([str(path), "-m", "m"])
    assert "expected a .dfy file" in capsys.readouterr().err


def test_missing_file_is_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit):
        parse_args([str(tmp_path / "nope.dfy"), "-m", "m"])
    assert "file not found" in capsys.readouterr().err


def test_directory_named_like_a_dfy_file_is_rejected(tmp_path):
    directory = tmp_path / "dir.dfy"
    directory.mkdir()
    with pytest.raises(SystemExit):
        parse_args([str(directory), "-m", "m"])


def test_defaults_to_sys_argv(dfy_file, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dafny-invariant", str(dfy_file), "-m", "from-argv"])
    assert parse_args().model == "from-argv"


def test_help_exits_with_zero_and_names_the_program(capsys):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["--help"])
    assert exit_info.value.code == 0
    assert "dafny-invariant" in capsys.readouterr().out


def test_cli_args_are_immutable(dfy_file):
    args = parse_args([str(dfy_file), "-m", "m"])
    with pytest.raises(AttributeError):
        args.model = "other" # type: ignore

def test_new_options_default_to_unset(dfy_file):
    args = parse_args([str(dfy_file), "-m", "m"])
    assert args.provider is None and args.provider_options is None
    assert args.max_tokens is None and args.temperature is None and args.report is None


def test_provider_and_options(dfy_file):
    args = parse_args([
        str(dfy_file), "-m", "m", "--provider", "anthropic",
        "--provider-option", "anthropic-version=2023-06-01", "--provider-option", "k=a=b",
    ])
    assert args.provider == "anthropic"
    assert args.provider_options == {"anthropic-version": "2023-06-01", "k": "a=b"}


@pytest.mark.parametrize("value", ["novalue", "=x", " =x"])
def test_provider_option_needs_key_and_value(dfy_file, value):
    with pytest.raises(SystemExit) as exit_info:
        parse_args([str(dfy_file), "-m", "m", "--provider-option", value])
    assert exit_info.value.code == 2


def test_empty_option_value_is_allowed(dfy_file):
    args = parse_args([str(dfy_file), "-m", "m", "--provider-option", "k="])
    assert args.provider_options == {"k": ""}


def test_generation_options(dfy_file, tmp_path):
    args = parse_args([
        str(dfy_file), "-m", "m", "--max-tokens", "8000", "--temperature", "0.6",
        "--report", str(tmp_path / "r.md"),
    ])
    assert args.max_tokens == 8000 and args.temperature == 0.6
    assert args.report == tmp_path / "r.md"


@pytest.mark.parametrize(
    "flags",
    [["--max-tokens", "0"], ["--max-tokens", "x"], ["--temperature", "-0.1"],
     ["--temperature", "2.5"], ["--temperature", "hot"], ["--provider", " "]],
)
def test_invalid_generation_options_exit_2(dfy_file, flags):
    with pytest.raises(SystemExit) as exit_info:
        parse_args([str(dfy_file), "-m", "m", *flags])
    assert exit_info.value.code == 2


def test_temperature_boundaries_are_accepted(dfy_file):
    assert parse_args([str(dfy_file), "-m", "m", "--temperature", "0"]).temperature == 0
    assert parse_args([str(dfy_file), "-m", "m", "--temperature", "2"]).temperature == 2


def test_verbose_flag(dfy_file):
    assert parse_args([str(dfy_file), "-m", "m"]).verbose is False
    assert parse_args([str(dfy_file), "-m", "m", "-v"]).verbose is True
    assert parse_args([str(dfy_file), "-m", "m", "--verbose"]).verbose is True
