import pytest

from adapters.llm.lmstudio_catalog import LMStudioCatalog
from adapters.llm.lmstudio_client import LMStudioClient
from domain import LLMUnavailableError, ModelInfo, ProviderConfig


def test_lists_chat_models_with_loaded_flag(lmstudio):
    models = LMStudioCatalog(lmstudio.base_url, timeout=5).list_models()
    assert models == [
        ModelInfo("qwen2.5-coder-3b-instruct", loaded=True),
        ModelInfo("llama-3.2-3b-instruct", loaded=False),
    ]


def test_embedding_and_decision_models_are_excluded(lmstudio):
    lmstudio.models_reply = {"models": [
        {"type": "embedding", "key": "e", "loaded_instances": []},
        {"type": "decision", "key": "d", "loaded_instances": []},
        {"type": "llm", "key": "l", "loaded_instances": []},
    ]}
    assert [m.id for m in LMStudioCatalog(lmstudio.base_url, 5).list_models()] == ["l"]


def test_model_without_loaded_instances_field_counts_as_not_loaded(lmstudio):
    lmstudio.models_reply = {"models": [{"type": "llm", "key": "l", "loaded_instances": []}]}
    assert LMStudioCatalog(lmstudio.base_url, 5).list_models() == [ModelInfo("l", loaded=False)]


def test_empty_model_list(lmstudio):
    lmstudio.models_reply = {"models": []}
    assert LMStudioCatalog(lmstudio.base_url, 5).list_models() == []


@pytest.mark.parametrize("suffix", ["/v1", "/v1/", "", "/"])
def test_url_is_built_from_the_server_root(lmstudio, suffix):
    LMStudioCatalog(f"{lmstudio.root_url}{suffix}", 5).list_models()
    assert lmstudio.paths == ["/api/v1/models"]


def test_is_read_only(lmstudio):
    LMStudioCatalog(lmstudio.base_url, 5).list_models()
    assert lmstudio.chat_count == 0


def test_unreachable_server():
    with pytest.raises(LLMUnavailableError, match="cannot list models"):
        LMStudioCatalog("http://127.0.0.1:1/v1", 2).list_models()


def test_http_error(lmstudio):
    lmstudio.models_status = 500
    with pytest.raises(LLMUnavailableError):
        LMStudioCatalog(lmstudio.base_url, 5).list_models()


def test_invalid_json(lmstudio):
    lmstudio.models_raw = b"<html>not json</html>"
    with pytest.raises(LLMUnavailableError):
        LMStudioCatalog(lmstudio.base_url, 5).list_models()


@pytest.mark.parametrize("payload", [{"data": []}, {}, [], {"models": None}, {"models": [{}]}])
def test_unexpected_payload_shape_is_reported_not_raised_raw(lmstudio, payload):
    lmstudio.models_reply = payload
    with pytest.raises(LLMUnavailableError):
        LMStudioCatalog(lmstudio.base_url, 5).list_models()


def test_slow_server_times_out(lmstudio):
    lmstudio.delay = 1.5
    with pytest.raises(LLMUnavailableError):
        LMStudioCatalog(lmstudio.base_url, 0.3).list_models()


def test_client_catalog_talks_to_the_same_server(lmstudio):
    client = LMStudioClient.from_config(ProviderConfig(base_url=lmstudio.base_url, timeout=5))
    assert client.catalog().list_models()[0].id == "qwen2.5-coder-3b-instruct"
