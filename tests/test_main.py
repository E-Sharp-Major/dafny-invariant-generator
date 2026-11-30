import sys
from pathlib import Path

import pytest

from application.ports import LLMClient
from domain import LLMUnavailableError
from invariant_generator.main import main


class FakeClient(LLMClient, name="fake-main"):
    calls: list = []
    reply = "invariant 0 <= i"
    error: Exception | None = None

    @classmethod
    def from_config(cls, cfg):
        return cls()

    def complete(self, messages, params):
        FakeClient.calls.append((list(messages), params))
        if FakeClient.error is not None:
            raise FakeClient.error
        return FakeClient.reply


@pytest.fixture(autouse=True)
def use_fake_provider(monkeypatch):
    FakeClient.calls = []
    FakeClient.reply = "invariant 0 <= i"
    FakeClient.error = None
    monkeypatch.setenv("DAFNY_INVARIANT_PROVIDER", "fake-main")


def test_success_prints_the_reply_and_returns_zero(dfy_file, capsys):
    assert main([str(dfy_file), "-m", "m1"]) == 0
    assert capsys.readouterr().out == "invariant 0 <= i\n"


def test_prompt_contains_the_program_text(dfy_file):
    dfy_file.write_text("method Special() { var x := 42; }", encoding="utf-8")
    main([str(dfy_file), "-m", "m1"])
    (messages, _), = FakeClient.calls
    assert [m.role for m in messages] == ["system", "user"]
    assert "method Special() { var x := 42; }" in messages[1].content
    assert "BEGIN DAFNY" in messages[1].content and "END DAFNY" in messages[1].content


def test_generation_parameters_come_from_settings(dfy_file):
    main([str(dfy_file), "-m", "qwen/qwen3-4b-thinking-2507"])
    (_, params), = FakeClient.calls
    assert params.model == "qwen/qwen3-4b-thinking-2507"
    assert params.ttl == 300 and params.temperature == 0.2


def test_ttl_flag_is_forwarded(dfy_file):
    main([str(dfy_file), "-m", "m", "--ttl", "0"])
    assert FakeClient.calls[0][1].ttl == 0


def test_works_with_non_ascii_source(dfy_file):
    dfy_file.write_text("// перевірка\nmethod M() {}", encoding="utf-8")
    assert main([str(dfy_file), "-m", "m"]) == 0
    assert "перевірка" in FakeClient.calls[0][0][1].content


def test_config_error_returns_2(dfy_file, capsys):
    assert main([str(dfy_file), "-m", "m", "-o", str(dfy_file)]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and "output path" in captured.err
    assert captured.out == "" and FakeClient.calls == []


def test_unknown_provider_returns_2(dfy_file, monkeypatch, capsys):
    monkeypatch.setenv("DAFNY_INVARIANT_PROVIDER", "nope")
    assert main([str(dfy_file), "-m", "m"]) == 2
    assert "unknown provider 'nope'" in capsys.readouterr().err


def test_llm_failure_returns_3(dfy_file, capsys):
    FakeClient.error = LLMUnavailableError("server went away")
    assert main([str(dfy_file), "-m", "m"]) == 3
    captured = capsys.readouterr()
    assert captured.err == "error: server went away\n" and captured.out == ""


def test_unreadable_input_returns_3_without_calling_the_model(dfy_file, monkeypatch, capsys):
    original = Path.read_text

    def read_text(self, *args, **kwargs):
        if self == dfy_file:
            raise OSError("denied")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert main([str(dfy_file), "-m", "m"]) == 3
    assert "cannot read" in capsys.readouterr().err
    assert FakeClient.calls == []


def test_usage_errors_exit_with_2_before_anything_runs(dfy_file):
    with pytest.raises(SystemExit) as exit_info:
        main([str(dfy_file)])
    assert exit_info.value.code == 2
    assert FakeClient.calls == []


def test_uses_sys_argv_when_called_without_arguments(dfy_file, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dafny-invariant", str(dfy_file), "-m", "from-argv"])
    assert main() == 0
    assert FakeClient.calls[0][1].model == "from-argv"
