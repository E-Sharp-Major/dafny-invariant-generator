import dataclasses
from pathlib import Path

import pytest

from domain import ConfigError, GenParams
from infrastructure.config import (
    DEFAULT_DAFNY_PATH,
    DEFAULT_MAX_REPAIR_ITERATIONS,
    DEFAULT_PROVIDER,
    DEFAULT_TIMEOUT,
    DEFAULT_TTL,
    ModelProfile,
    Settings,
)


def resolve(path, **kwargs):
    kwargs.setdefault("env", {})
    return Settings.resolve(path=path, model=kwargs.pop("model", "m"), **kwargs)


def test_defaults(dfy_file):
    settings = resolve(dfy_file)
    assert settings.input_path == dfy_file
    assert settings.provider == DEFAULT_PROVIDER == "lmstudio"
    assert settings.dafny_path == DEFAULT_DAFNY_PATH
    assert settings.max_repair_iterations == DEFAULT_MAX_REPAIR_ITERATIONS
    assert settings.timeout == DEFAULT_TIMEOUT
    assert settings.model.ttl == DEFAULT_TTL
    assert settings.provider_config.base_url is None
    assert settings.provider_config.timeout == DEFAULT_TIMEOUT


def test_default_output_is_next_to_input(dfy_file):
    assert resolve(dfy_file).output_path == dfy_file.with_name("program.inv.dfy")


def test_explicit_output_is_used(dfy_file, tmp_path):
    out = tmp_path / "elsewhere.dfy"
    assert resolve(dfy_file, output=out).output_path == out


def test_output_equal_to_input_is_rejected(dfy_file):
    with pytest.raises(ConfigError, match="output path must differ"):
        resolve(dfy_file, output=dfy_file)


def test_output_equal_to_input_through_a_different_spelling_is_rejected(dfy_file):
    sneaky = dfy_file.parent / "." / dfy_file.name
    with pytest.raises(ConfigError):
        resolve(dfy_file, output=sneaky)


def test_provider_precedence_flag_over_env_over_default(dfy_file):
    assert resolve(dfy_file, env={"DAFNY_INVARIANT_PROVIDER": "envp"}).provider == "envp"
    assert resolve(dfy_file, provider="flagp",
                   env={"DAFNY_INVARIANT_PROVIDER": "envp"}).provider == "flagp"


def test_dafny_path_precedence(dfy_file):
    assert resolve(dfy_file, env={"DAFNY_PATH": "from-env"}).dafny_path == "from-env"
    assert resolve(dfy_file, dafny_path="from-flag",
                   env={"DAFNY_PATH": "from-env"}).dafny_path == "from-flag"


def test_empty_env_values_fall_back_to_defaults(dfy_file):
    settings = resolve(dfy_file, env={"DAFNY_PATH": "", "DAFNY_INVARIANT_PROVIDER": ""})
    assert settings.dafny_path == DEFAULT_DAFNY_PATH
    assert settings.provider == DEFAULT_PROVIDER


def test_zero_values_are_kept_and_not_replaced_by_defaults(dfy_file):
    settings = resolve(dfy_file, ttl=0, max_repair_iterations=0)
    assert settings.model.ttl == 0
    assert settings.max_repair_iterations == 0


def test_timeout_reaches_settings_and_provider_config(dfy_file):
    settings = resolve(dfy_file, timeout=900.0)
    assert settings.timeout == 900.0
    assert settings.provider_config.timeout == 900.0


def test_base_url_and_options_reach_provider_config(dfy_file):
    options = {"a": "1"}
    settings = resolve(dfy_file, base_url="http://h/v1", provider_options=options)
    assert settings.provider_config.base_url == "http://h/v1"
    assert settings.provider_config.options == {"a": "1"}
    options["a"] = "changed"
    assert settings.provider_config.options == {"a": "1"}


def test_resolve_accepts_all_fields_of_cli_args(dfy_file):
    from cli.args import parse_args

    args = parse_args([str(dfy_file), "-m", "q", "--ttl", "10", "--timeout", "5"])
    settings = Settings.resolve(**dataclasses.asdict(args), env={})
    assert settings.model.id == "q" and settings.model.ttl == 10 and settings.timeout == 5


def test_environment_is_read_when_env_is_not_given(dfy_file, monkeypatch):
    monkeypatch.setenv("DAFNY_PATH", "from-process-env")
    assert Settings.resolve(path=dfy_file, model="m").dafny_path == "from-process-env"


def test_model_profile_converts_to_gen_params():
    profile = ModelProfile(id="m", temperature=0.6, max_tokens=4096, ttl=30)
    assert profile.to_gen_params() == GenParams(
        model="m", temperature=0.6, max_tokens=4096, ttl=30
    )


def test_model_profile_defaults():
    profile = ModelProfile(id="m")
    assert profile.temperature == 0.2 and profile.max_tokens is None
    assert profile.ttl == DEFAULT_TTL


def test_settings_are_immutable(dfy_file):
    with pytest.raises(dataclasses.FrozenInstanceError):
        resolve(dfy_file).provider = "other" # type: ignore


def test_paths_are_path_objects(dfy_file):
    settings = resolve(dfy_file)
    assert isinstance(settings.input_path, Path) and isinstance(settings.output_path, Path)


def test_temperature_and_max_tokens_reach_the_model_profile(dfy_file):
    settings = resolve(dfy_file, temperature=0.6, max_tokens=8000)
    params = settings.model.to_gen_params()
    assert params.temperature == 0.6 and params.max_tokens == 8000


def test_temperature_zero_is_not_replaced_by_the_default(dfy_file):
    assert resolve(dfy_file, temperature=0.0).model.temperature == 0.0


def test_generation_defaults(dfy_file):
    settings = resolve(dfy_file)
    assert settings.model.temperature == 0.2 and settings.model.max_tokens is None
    assert settings.report_path is None


def test_report_path_is_kept(dfy_file, tmp_path):
    assert resolve(dfy_file, report=tmp_path / "r.md").report_path == tmp_path / "r.md"


def test_report_must_not_overwrite_the_input(dfy_file):
    with pytest.raises(ConfigError, match="report path must differ"):
        resolve(dfy_file, report=dfy_file)


def test_report_must_not_overwrite_the_output(dfy_file, tmp_path):
    out = tmp_path / "out.dfy"
    with pytest.raises(ConfigError, match="report path must differ"):
        resolve(dfy_file, output=out, report=out)
    with pytest.raises(ConfigError, match="report path must differ"):
        resolve(dfy_file, report=dfy_file.with_name("program.inv.dfy"))


def test_provider_options_and_provider_flag(dfy_file):
    settings = resolve(dfy_file, provider="anthropic", provider_options={"a": "b"})
    assert settings.provider == "anthropic" and settings.provider_config.options == {"a": "b"}


def test_verbose_setting(dfy_file):
    assert resolve(dfy_file).verbose is False
    assert resolve(dfy_file, verbose=True).verbose is True
