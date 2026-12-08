import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from adapters.llm import discover_providers
from adapters.llm.anthropic_client import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_VERSION,
    AnthropicClient,
)
from application.ports import LLMClient
from domain import (
    ConfigError,
    GenParams,
    LLMUnavailableError,
    Message,
    ModelNotFoundError,
    ProviderConfig,
    Usage,
)

MESSAGES = [Message("system", "be brief"), Message("user", "write an invariant")]


class FakeAnthropic:
    def __init__(self):
        self.base_url = ""
        self.status = 200
        self.reply = {
            "content": [{"type": "text", "text": "invariant 0 <= i"}],
            "stop_reason": "end_turn",
        }
        self.raw = None
        self.delay = 0.0
        self.last_body = None
        self.last_headers = None
        self.paths = []


@pytest.fixture
def server():
    fake = FakeAnthropic()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args, **kwargs):
            pass

        def do_POST(self):
            fake.paths.append(self.path)
            fake.last_headers = {k.lower(): v for k, v in self.headers.items()}
            fake.last_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(fake.delay)
            data = fake.raw if fake.raw is not None else json.dumps(fake.reply).encode()
            self.send_response(fake.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    fake.base_url = f"http://127.0.0.1:{httpd.server_port}"
    yield fake
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)


@pytest.fixture
def client(server):
    return AnthropicClient.from_config(ProviderConfig(base_url=server.base_url, timeout=5))


def error_body(message):
    return json.dumps({"type": "error", "error": {"type": "x", "message": message}}).encode()


def test_is_registered_and_discovered():
    assert discover_providers()["anthropic"] is AnthropicClient
    assert LLMClient.providers()["anthropic"] is AnthropicClient


def test_returns_the_reply_text(client):
    assert client.complete(MESSAGES, GenParams("claude-x")).text == "invariant 0 <= i"


def test_posts_to_the_messages_endpoint_with_key_and_version(client, server):
    client.complete(MESSAGES, GenParams("claude-x"))
    assert server.paths == ["/v1/messages"]
    assert server.last_headers["x-api-key"] == "sk-test"
    assert server.last_headers["anthropic-version"] == DEFAULT_VERSION


def test_system_message_goes_to_the_system_field(client, server):
    client.complete(MESSAGES, GenParams("claude-x", temperature=0.6, max_tokens=64))
    body = server.last_body
    assert body["system"] == "be brief"
    assert body["messages"] == [{"role": "user", "content": "write an invariant"}]
    assert body["model"] == "claude-x" and body["temperature"] == 0.6 and body["max_tokens"] == 64


def test_max_tokens_has_a_default_because_the_api_requires_it(client, server):
    client.complete(MESSAGES, GenParams("claude-x"))
    assert server.last_body["max_tokens"] == DEFAULT_MAX_TOKENS


def test_no_system_field_without_a_system_message(client, server):
    client.complete([Message("user", "hi")], GenParams("claude-x"))
    assert "system" not in server.last_body


def test_ttl_is_not_sent(client, server):
    client.complete(MESSAGES, GenParams("claude-x", ttl=300))
    assert "ttl" not in server.last_body


def test_text_blocks_are_joined_and_other_blocks_ignored(client, server):
    server.reply = {
        "content": [
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "invariant a\n"},
            {"type": "text", "text": "invariant b"},
        ]
    }
    assert client.complete(MESSAGES, GenParams("m")).text == "invariant a\ninvariant b"


@pytest.mark.parametrize("reply", [{"content": []}, {"content": [{"type": "text", "text": "  "}]}, {}])
def test_empty_reply_is_an_error_with_the_stop_reason(client, server, reply):
    server.reply = {**reply, "stop_reason": "max_tokens"}
    with pytest.raises(LLMUnavailableError, match="empty response.*max_tokens"):
        client.complete(MESSAGES, GenParams("m"))


def test_unknown_model_is_model_not_found(client, server):
    server.status, server.raw = 404, error_body("model: nope")
    with pytest.raises(ModelNotFoundError, match="does not know the model 'nope'"):
        client.complete(MESSAGES, GenParams("nope"))


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_is_reported_with_the_api_message(client, server, status):
    server.status, server.raw = status, error_body("invalid x-api-key")
    with pytest.raises(LLMUnavailableError, match=f"rejected the API key \\(HTTP {status}\\): invalid x-api-key"):
        client.complete(MESSAGES, GenParams("m"))


@pytest.mark.parametrize("status", [429, 500, 529])
def test_other_http_errors_carry_status_and_message(client, server, status):
    server.status, server.raw = status, error_body("overloaded")
    with pytest.raises(LLMUnavailableError, match=f"HTTP {status}: overloaded"):
        client.complete(MESSAGES, GenParams("m"))


def test_http_error_without_a_json_body(client, server):
    server.status, server.raw = 502, b"<html>bad gateway</html>"
    with pytest.raises(LLMUnavailableError, match="HTTP 502"):
        client.complete(MESSAGES, GenParams("m"))


def test_unreadable_success_body(client, server):
    server.raw = b"not json"
    with pytest.raises(LLMUnavailableError, match="unreadable response"):
        client.complete(MESSAGES, GenParams("m"))


def test_unreachable_server():
    client = AnthropicClient.from_config(ProviderConfig(base_url="http://127.0.0.1:9", timeout=2))
    with pytest.raises(LLMUnavailableError, match="cannot reach"):
        client.complete(MESSAGES, GenParams("m"))


def test_timeout(server):
    server.delay = 1.0
    client = AnthropicClient.from_config(ProviderConfig(base_url=server.base_url, timeout=0.2))
    with pytest.raises(LLMUnavailableError, match="cannot reach"):
        client.complete(MESSAGES, GenParams("m"))


def test_missing_api_key_is_a_config_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        AnthropicClient.from_config(ProviderConfig())


def test_base_url_precedence_flag_env_default(monkeypatch):
    assert AnthropicClient.from_config(ProviderConfig())._base_url == DEFAULT_BASE_URL
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://env/")
    assert AnthropicClient.from_config(ProviderConfig())._base_url == "http://env"
    assert AnthropicClient.from_config(ProviderConfig(base_url="http://flag"))._base_url == "http://flag"


def test_api_version_can_be_set_with_a_provider_option(server):
    cfg = ProviderConfig(base_url=server.base_url, options={"anthropic-version": "2099-01-01"})
    AnthropicClient.from_config(cfg).complete(MESSAGES, GenParams("m"))
    assert server.last_headers["anthropic-version"] == "2099-01-01"


def test_has_no_catalog(client):
    assert client.catalog() is None


def test_usage_and_stop_reason_are_read_from_the_response(client, server):
    server.reply = {
        "content": [{"type": "text", "text": "invariant a"}],
        "usage": {"input_tokens": 120, "output_tokens": 35},
        "stop_reason": "end_turn",
    }
    completion = client.complete(MESSAGES, GenParams("m"))
    assert completion.usage == Usage(prompt_tokens=120, completion_tokens=35)
    assert completion.usage.reasoning_tokens is None and completion.usage.total_tokens == 155
    assert completion.finish_reason == "end_turn"


@pytest.mark.parametrize("usage", [None, "many", {"input_tokens": "x", "output_tokens": True}])
def test_missing_or_odd_usage_gives_zero_counts(client, server, usage):
    server.reply = {"content": [{"type": "text", "text": "invariant a"}], "usage": usage}
    assert client.complete(MESSAGES, GenParams("m")).usage == Usage()
