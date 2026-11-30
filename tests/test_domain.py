import dataclasses

import pytest

import domain
from domain import (
    ConfigError,
    DafnyInvariantError,
    DafnyNotFoundError,
    GenerateInvariantResult,
    GenParams,
    InfrastructureError,
    LLMUnavailableError,
    Message,
    ModelInfo,
    ModelNotFoundError,
    ProviderConfig,
    VerificationResult,
)


def test_message_is_immutable():
    message = Message("user", "hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        message.content = "other" # type: ignore


def test_gen_params_defaults():
    params = GenParams(model="m")
    assert params.temperature == 0.2
    assert params.max_tokens is None
    assert params.ttl is None


def test_verification_result_defaults_to_no_errors():
    result = VerificationResult(ok=True)
    assert result.errors == ()


def test_provider_config_defaults():
    config = ProviderConfig()
    assert config.base_url is None
    assert config.timeout == 120.0
    assert config.options == {}


def test_provider_config_options_are_not_shared_between_instances():
    assert ProviderConfig().options is not ProviderConfig().options


def test_simple_dataclasses_hold_values():
    assert GenerateInvariantResult("x").result == "x"
    assert ModelInfo(id="m", loaded=True).loaded is True


def test_config_error_is_not_an_infrastructure_error():
    assert issubclass(ConfigError, DafnyInvariantError)
    assert not issubclass(ConfigError, InfrastructureError)


@pytest.mark.parametrize(
    "error", [LLMUnavailableError, ModelNotFoundError, DafnyNotFoundError]
)
def test_infrastructure_errors_share_a_base(error):
    assert issubclass(error, InfrastructureError)
    assert issubclass(error, DafnyInvariantError)


def test_everything_in_all_is_importable():
    for name in domain.__all__:
        assert hasattr(domain, name)
