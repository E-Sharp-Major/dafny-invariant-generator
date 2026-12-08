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
    Usage,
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


def test_usage_splits_the_answer_from_the_thinking():
    usage = Usage(prompt_tokens=100, completion_tokens=70, reasoning_tokens=50)
    assert usage.answer_tokens == 20 and usage.total_tokens == 170


def test_usage_without_a_thinking_count_counts_everything_as_answer():
    usage = Usage(prompt_tokens=10, completion_tokens=7)
    assert usage.reasoning_tokens is None and usage.answer_tokens == 7


def test_usages_add_up_and_unknown_thinking_stays_unknown():
    assert Usage(1, 2) + Usage(3, 4) == Usage(4, 6, None)
    assert Usage(1, 5, 3) + Usage(1, 2) == Usage(2, 7, 3)
    assert (Usage(1, 5, 3, estimated=True) + Usage(1, 2, 0)).estimated
    assert Usage() + Usage() == Usage()
