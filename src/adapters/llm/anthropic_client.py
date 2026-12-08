import json
import os
import socket
import urllib.error
import urllib.request
from collections.abc import Sequence

from application.ports import LLMClient
from domain import (
    Completion,
    ConfigError,
    GenParams,
    LLMUnavailableError,
    Message,
    ModelNotFoundError,
    ProviderConfig,
    Usage,
)

DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 4096


class AnthropicClient(LLMClient, name="anthropic"):
    """Claude through the Anthropic Messages API

    The key is read from ANTHROPIC_API_KEY, the endpoint can be overridden with
    ``--base-url`` or ANTHROPIC_BASE_URL. The API requires ``max_tokens``, so
    ``DEFAULT_MAX_TOKENS`` is used when the caller sets none. ``ttl`` has no meaning here
    """

    def __init__(self, base_url: str, api_key: str, timeout: float, version: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._version = version

    @classmethod
    def from_config(cls, cfg: ProviderConfig) -> "AnthropicClient":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ConfigError("the anthropic provider needs the ANTHROPIC_API_KEY environment variable")
        return cls(
            base_url=cfg.base_url or os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_BASE_URL,
            api_key=api_key,
            timeout=cfg.timeout,
            version=cfg.options.get("anthropic-version", DEFAULT_VERSION),
        )

    def complete(self, messages: Sequence[Message], params: GenParams) -> Completion:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        body: dict = {
            "model": params.model,
            "max_tokens": params.max_tokens or DEFAULT_MAX_TOKENS,
            "temperature": params.temperature,
            "messages": [
                {"role": m.role, "content": m.content} for m in messages if m.role != "system"
            ],
        }
        if system:
            body["system"] = system

        request = urllib.request.Request(
            f"{self._base_url}/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": self._version,
            },
            method="POST",
        )
        payload = self._send(request, params.model)

        text = "".join(
            block.get("text", "")
            for block in payload.get("content") or []
            if isinstance(block, dict) and block.get("type") == "text"
        )
        if not text.strip():
            reason = payload.get("stop_reason")
            raise LLMUnavailableError(f"the model returned an empty response (stop reason: {reason})")
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        return Completion(
            text,
            Usage(
                prompt_tokens=_count(usage.get("input_tokens")),
                completion_tokens=_count(usage.get("output_tokens")),
            ),
            payload.get("stop_reason"),
        )

    def _send(self, request: urllib.request.Request, model: str) -> dict:
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            message = _api_message(exc)
            if exc.code == 404:
                raise ModelNotFoundError(f"Anthropic does not know the model '{model}'") from exc
            if exc.code in (401, 403):
                raise LLMUnavailableError(
                    f"Anthropic rejected the API key (HTTP {exc.code}): {message}"
                ) from exc
            raise LLMUnavailableError(f"Anthropic returned HTTP {exc.code}: {message}") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
            raise LLMUnavailableError(f"cannot reach {self._base_url}: {exc}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LLMUnavailableError(f"unreadable response from {self._base_url}: {exc}") from exc


def _count(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _api_message(exc: urllib.error.HTTPError) -> str:
    try:
        return json.loads(exc.read().decode("utf-8"))["error"]["message"]
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return exc.reason if isinstance(exc.reason, str) else str(exc)
