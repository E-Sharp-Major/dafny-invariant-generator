import pytest

from adapters.llm.lmstudio_client import DEFAULT_BASE_URL, LMStudioClient
from application.ports import LLMClient
from domain import (
    GenParams,
    LLMUnavailableError,
    Message,
    ModelNotFoundError,
    ProviderConfig,
)

MESSAGES = [Message("system", "be brief"), Message("user", "write an invariant")]


@pytest.fixture
def client(lmstudio):
    return LMStudioClient.from_config(ProviderConfig(base_url=lmstudio.base_url, timeout=5))


def test_is_registered_as_lmstudio():
    assert LLMClient.providers()["lmstudio"] is LMStudioClient


def test_returns_the_reply_text(client):
    assert client.complete(MESSAGES, GenParams("m1")) == "invariant 0 <= i"


def test_sends_model_messages_and_parameters(client, lmstudio):
    client.complete(MESSAGES, GenParams("m1", temperature=0.6, max_tokens=64, ttl=300))
    sent = lmstudio.last_chat
    assert sent["model"] == "m1"
    assert sent["temperature"] == 0.6
    assert sent["max_tokens"] == 64
    assert sent["ttl"] == 300
    assert sent["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "write an invariant"},
    ]


def test_ttl_zero_is_sent(client, lmstudio):
    client.complete(MESSAGES, GenParams("m1", ttl=0))
    assert lmstudio.last_chat["ttl"] == 0


def test_optional_parameters_are_omitted_when_unset(client, lmstudio):
    client.complete(MESSAGES, GenParams("m1"))
    assert "ttl" not in lmstudio.last_chat
    assert "max_tokens" not in lmstudio.last_chat
    assert lmstudio.last_chat["temperature"] == 0.2


def test_posts_to_the_chat_completions_endpoint(client, lmstudio):
    client.complete(MESSAGES, GenParams("m1"))
    assert lmstudio.paths == ["/v1/chat/completions"]


@pytest.mark.parametrize("content", ["", "   \n", None])
def test_empty_reply_is_an_error(client, lmstudio, content):
    lmstudio.chat_reply = {"choices": [{"message": {"content": content}}]}
    with pytest.raises(LLMUnavailableError, match="empty"):
        client.complete(MESSAGES, GenParams("m1"))


def test_thinking_model_that_never_answered_is_an_error(client, lmstudio):
    lmstudio.chat_reply = {"choices": [{"message": {
        "content": "", "reasoning_content": "let me think..."}, "finish_reason": "stop"}]}
    with pytest.raises(LLMUnavailableError):
        client.complete(MESSAGES, GenParams("m1"))


def test_no_choices_is_an_error(client, lmstudio):
    lmstudio.chat_reply = {"choices": []}
    with pytest.raises(LLMUnavailableError):
        client.complete(MESSAGES, GenParams("m1"))


def test_404_means_unknown_model(client, lmstudio):
    lmstudio.chat_status = 404
    lmstudio.chat_reply = {"error": {"message": "model not found"}}
    with pytest.raises(ModelNotFoundError, match="ghost"):
        client.complete(MESSAGES, GenParams("ghost"))


def test_server_error_reports_the_status_and_message(client, lmstudio):
    lmstudio.chat_status = 500
    lmstudio.chat_reply = {"error": {"message": "failed to load model"}}
    with pytest.raises(LLMUnavailableError, match="HTTP 500"):
        client.complete(MESSAGES, GenParams("m1"))


def test_failed_request_is_not_retried(client, lmstudio):
    lmstudio.chat_status = 500
    lmstudio.chat_reply = {"error": {"message": "x"}}
    with pytest.raises(LLMUnavailableError):
        client.complete(MESSAGES, GenParams("m1"))
    assert lmstudio.chat_count == 1


def test_unreachable_server_is_an_error():
    unreachable = LMStudioClient.from_config(
        ProviderConfig(base_url="http://127.0.0.1:1/v1", timeout=2)
    )
    with pytest.raises(LLMUnavailableError):
        unreachable.complete(MESSAGES, GenParams("m1"))


def test_slow_answer_is_an_error_not_a_hang(lmstudio):
    lmstudio.delay = 1.5
    slow = LMStudioClient.from_config(ProviderConfig(base_url=lmstudio.base_url, timeout=0.3))
    with pytest.raises(LLMUnavailableError):
        slow.complete(MESSAGES, GenParams("m1"))


def test_base_url_precedence_flag_over_env_over_default(monkeypatch):
    monkeypatch.delenv("LMSTUDIO_BASE_URL", raising=False)
    assert LMStudioClient.from_config(ProviderConfig())._base_url == DEFAULT_BASE_URL
    monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://envhost:9/v1")
    assert LMStudioClient.from_config(ProviderConfig())._base_url == "http://envhost:9/v1"
    flagged = LMStudioClient.from_config(ProviderConfig(base_url="http://flag/v1"))
    assert flagged._base_url == "http://flag/v1"


def test_api_key_defaults_and_can_come_from_env(lmstudio, monkeypatch):
    config = ProviderConfig(base_url=lmstudio.base_url, timeout=5)
    monkeypatch.delenv("LMSTUDIO_API_KEY", raising=False)
    LMStudioClient.from_config(config).complete(MESSAGES, GenParams("m1"))
    assert lmstudio.last_headers["authorization"] == "Bearer lm-studio"
    monkeypatch.setenv("LMSTUDIO_API_KEY", "secret")
    LMStudioClient.from_config(config).complete(MESSAGES, GenParams("m1"))
    assert lmstudio.last_headers["authorization"] == "Bearer secret"


def test_provider_config_timeout_is_used():
    assert LMStudioClient.from_config(ProviderConfig(timeout=7))._timeout == 7


def test_exposes_a_catalog(client):
    catalog = client.catalog()
    assert catalog is not None and callable(catalog.list_models)
