import pytest

from adapters.dafny.dafny_cli_verifier import DafnyCliVerifier
from adapters.llm.lmstudio_client import LMStudioClient
from application.ports import LLMClient
from domain import Completion, ConfigError
from infrastructure.bootstrap import build_llm_client, build_pipeline, build_verifier
from infrastructure.config import Settings


def settings_for(path, **kwargs):
    return Settings.resolve(path=path, model="m", env={}, **kwargs)


def test_default_provider_is_lmstudio(dfy_file):
    assert isinstance(build_llm_client(settings_for(dfy_file)), LMStudioClient)


def test_base_url_from_settings_reaches_the_client(dfy_file):
    client = build_llm_client(settings_for(dfy_file, base_url="http://h:5/v1"))
    assert client._base_url == "http://h:5/v1" # type: ignore


def test_unknown_provider_lists_the_available_ones(dfy_file):
    with pytest.raises(ConfigError, match="unknown provider 'nope'; available: .*lmstudio"):
        build_llm_client(settings_for(dfy_file, provider="nope"))


def test_a_newly_registered_provider_is_used_without_touching_bootstrap(dfy_file):
    class Extra(LLMClient, name="bootstrap-extra"):
        @classmethod
        def from_config(cls, cfg):
            return cls()

        def complete(self, messages, params):
            return "x"

    client = build_llm_client(settings_for(dfy_file, provider="bootstrap-extra"))
    assert isinstance(client, Extra)


def test_build_verifier_uses_the_configured_executable(dfy_file, fake_dafny):
    fake = fake_dafny(output="Dafny program verifier finished with 1 verified, 0 errors\n")
    verifier = build_verifier(settings_for(dfy_file, dafny_path=fake))
    assert isinstance(verifier, DafnyCliVerifier)
    assert verifier.verify("src").ok


def test_build_pipeline_wires_client_verifier_and_limits(dfy_file, fake_dafny, monkeypatch):
    monkeypatch.setenv("DAFNY_INVARIANT_PROVIDER", "bootstrap-pipeline")

    class Stub(LLMClient, name="bootstrap-pipeline"):
        @classmethod
        def from_config(cls, cfg):
            return cls()

        def complete(self, messages, params):
            return Completion("invariant 0 <= i")

    body = (
        "import sys, pathlib\n"
        "src = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8')\n"
        "if sys.argv[1] == 'verify' and 'invariant' not in src:\n"
        "    print('program.dfy(1,1): Error: unproved'); sys.exit(4)\n"
        "print('Dafny program verifier finished with 1 verified, 0 errors')\n"
    )
    dafny = fake_dafny(body=body)
    settings = Settings.resolve(path=dfy_file, model="m", dafny_path=dafny,
                                max_repair_iterations=0)
    candidates = []
    pipeline = build_pipeline(settings, on_candidate=candidates.append)
    source = "// @AI : Generate Invariant\nwhile i < n\n{\n}\n"
    result = pipeline.run(source)
    assert result.ok and result.repair_rounds == 0
    assert "invariant 0 <= i" in result.source and candidates == [result.source]
