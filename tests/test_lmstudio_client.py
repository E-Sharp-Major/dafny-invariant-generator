import pytest

from adapters.llm.lmstudio_client import DEFAULT_BASE_URL, LMStudioClient
from application.ports import LLMClient
from domain import (
    GenParams,
    LLMUnavailableError,
    Message,
    ModelNotFoundError,
    ProviderConfig,
    Usage,
)

MESSAGES = [Message("system", "be brief"), Message("user", "write an invariant")]


@pytest.fixture
def client(lmstudio):
    return LMStudioClient.from_config(ProviderConfig(base_url=lmstudio.base_url, timeout=5))


def test_is_registered_as_lmstudio():
    assert LLMClient.providers()["lmstudio"] is LMStudioClient


def test_returns_the_reply_text(client):
    assert client.complete(MESSAGES, GenParams("m1")).text == "invariant 0 <= i"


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
    with pytest.raises(LLMUnavailableError, match="cannot reach LM Studio|gave no answer within 2"):
        unreachable.complete(MESSAGES, GenParams("m1"))


def test_slow_answer_is_an_error_not_a_hang(lmstudio):
    lmstudio.delay = 1.5
    slow = LMStudioClient.from_config(ProviderConfig(base_url=lmstudio.base_url, timeout=0.3))
    with pytest.raises(LLMUnavailableError) as info:
        slow.complete(MESSAGES, GenParams("m1"))
    assert "gave no answer within 0.3 seconds" in str(info.value)
    assert "still thinking" in str(info.value) and "--timeout" in str(info.value)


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


def reply(content="invariant a", usage=None, finish="stop", **message):
    body = {"choices": [{"message": {"content": content, **message}, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return body


def test_usage_is_read_from_the_response(client, lmstudio):
    lmstudio.chat_reply = reply(usage={"prompt_tokens": 800, "completion_tokens": 90, "total_tokens": 890})
    completion = client.complete(MESSAGES, GenParams("m1"))
    assert completion.usage == Usage(prompt_tokens=800, completion_tokens=90, reasoning_tokens=None)
    assert completion.usage.answer_tokens == 90 and completion.usage.total_tokens == 890
    assert completion.finish_reason == "stop"


def test_reasoning_tokens_reported_by_the_server_are_used_as_they_are(client, lmstudio):
    lmstudio.chat_reply = reply(
        usage={
            "prompt_tokens": 10, "completion_tokens": 100,
            "completion_tokens_details": {"reasoning_tokens": 70},
        },
        reasoning_content="x" * 5,
    )
    usage = client.complete(MESSAGES, GenParams("m1")).usage
    assert (usage.answer_tokens, usage.reasoning_tokens, usage.estimated) == (30, 70, False)


def test_thinking_is_estimated_from_text_lengths_when_the_server_does_not_count_it(client, lmstudio):
    lmstudio.chat_reply = reply(
        "a" * 100, usage={"prompt_tokens": 5, "completion_tokens": 200}, reasoning_content="b" * 300
    )
    usage = client.complete(MESSAGES, GenParams("m1")).usage
    assert (usage.reasoning_tokens, usage.answer_tokens, usage.estimated) == (150, 50, True)


def test_think_tags_in_the_text_are_estimated_too(client, lmstudio):
    lmstudio.chat_reply = reply(
        "<think>" + "b" * 300 + "</think>" + "a" * 100, usage={"prompt_tokens": 5, "completion_tokens": 400}
    )
    usage = client.complete(MESSAGES, GenParams("m1")).usage
    assert usage.reasoning_tokens == 300 and usage.estimated


def test_a_model_without_thinking_has_unknown_thinking_tokens(client, lmstudio):
    lmstudio.chat_reply = reply(usage={"prompt_tokens": 5, "completion_tokens": 20})
    assert client.complete(MESSAGES, GenParams("m1")).usage.reasoning_tokens is None


def test_a_zero_thinking_count_from_the_server_is_kept(client, lmstudio):
    lmstudio.chat_reply = reply(
        usage={"prompt_tokens": 5, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 0}}
    )
    assert client.complete(MESSAGES, GenParams("m1")).usage.reasoning_tokens == 0


def test_a_response_without_usage_gives_zero_counts(client, lmstudio):
    lmstudio.chat_reply = reply()
    assert client.complete(MESSAGES, GenParams("m1")).usage == Usage()


def test_the_token_limit_message_names_the_generated_tokens(client, lmstudio):
    lmstudio.chat_reply = reply(
        "", usage={"prompt_tokens": 5, "completion_tokens": 4096}, finish="length", reasoning_content="hmm"
    )
    with pytest.raises(LLMUnavailableError, match="after 4096 generated token"):
        client.complete(MESSAGES, GenParams("m1"))


def test_a_length_stop_is_reported_to_the_caller(client, lmstudio):
    lmstudio.chat_reply = reply("invariant a", finish="length")
    assert client.complete(MESSAGES, GenParams("m1")).finish_reason == "length"


def test_a_cut_off_thinking_reply_says_so(client, lmstudio):
    lmstudio.chat_reply = reply("", finish="length", reasoning_content="hmm")
    with pytest.raises(LLMUnavailableError, match="cut off by the token limit.*--max-tokens"):
        client.complete(MESSAGES, GenParams("m1"))


def test_an_empty_reply_without_a_length_stop_is_a_plain_empty_response(client, lmstudio):
    lmstudio.chat_reply = reply("", finish="stop")
    with pytest.raises(LLMUnavailableError, match="empty response"):
        client.complete(MESSAGES, GenParams("m1"))
