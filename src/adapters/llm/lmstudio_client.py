import os
import re
from collections.abc import Sequence

import openai
from openai import OpenAI

from application.ports import LLMClient, ModelCatalog
from domain import (
    Completion,
    GenParams,
    LLMUnavailableError,
    Message,
    ModelNotFoundError,
    ProviderConfig,
    Usage,
)

from .lmstudio_catalog import LMStudioCatalog

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"  # LM Studio ignores the key, the OpenAI SDK requires one

_THINK_BLOCK = re.compile(r"<think>(.*?)(?:</think>|$)", re.DOTALL | re.IGNORECASE)


class LMStudioClient(LLMClient, name="lmstudio"):
    """LM Studio through its OpenAI-compatible chat API

    LM Studio specifics live here and nowhere else: the ``ttl`` field that limits how
    long a JIT-loaded model stays in VRAM, the token usage including thinking tokens,
    and the model catalog returned by ``catalog()``
    """

    def __init__(self, base_url: str, api_key: str, timeout: float) -> None:
        self._base_url = base_url
        self._timeout = timeout
        # No SDK retries: against a local server a failure should surface at once.
        self._client = OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0
        )

    @classmethod
    def from_config(cls, cfg: ProviderConfig) -> "LMStudioClient":
        return cls(
            base_url=cfg.base_url or os.environ.get("LMSTUDIO_BASE_URL") or DEFAULT_BASE_URL,
            api_key=os.environ.get("LMSTUDIO_API_KEY") or DEFAULT_API_KEY,
            timeout=cfg.timeout,
        )

    def complete(self, messages: Sequence[Message], params: GenParams) -> Completion:
        request: dict = {
            "model": params.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": params.temperature,
        }
        if params.max_tokens is not None:
            request["max_tokens"] = params.max_tokens
        if params.ttl is not None:
            request["extra_body"] = {"ttl": params.ttl}  # LM Studio idle TTL, seconds

        try:
            response = self._client.chat.completions.create(**request)
        except openai.NotFoundError as exc:
            raise ModelNotFoundError(
                f"LM Studio does not know the model '{params.model}'"
            ) from exc
        except openai.APITimeoutError as exc:
            raise LLMUnavailableError(
                f"LM Studio at {self._base_url} gave no answer within {self._timeout:g} seconds: "
                f"either the server is not running or not reachable, or the model is too slow or "
                f"still thinking (check the server, raise --timeout or use a faster model)"
            ) from exc
        except openai.APIConnectionError as exc:
            raise LLMUnavailableError(
                f"cannot reach LM Studio at {self._base_url} "
                f"(is the local server running?): {exc}"
            ) from exc
        except openai.APIStatusError as exc:
            raise LLMUnavailableError(
                f"LM Studio returned HTTP {exc.status_code}: {exc.message}"
            ) from exc

        choice = response.choices[0] if response.choices else None
        content = choice.message.content if choice else None
        usage = _usage(response, choice)
        if not content or not content.strip():
            if choice is not None and choice.finish_reason == "length":
                raise LLMUnavailableError(
                    f"the reply was cut off by the token limit after {usage.completion_tokens} "
                    f"generated token(s) before the model finished thinking, raise --max-tokens "
                    f"or use a model that does not think"
                )
            raise LLMUnavailableError("the model returned an empty response")
        return Completion(content, usage, choice.finish_reason if choice else None)

    def catalog(self) -> ModelCatalog:
        return LMStudioCatalog(self._base_url, self._timeout)


def _usage(response, choice) -> Usage:
    reported = getattr(response, "usage", None)
    prompt = _count(getattr(reported, "prompt_tokens", None))
    completion = _count(getattr(reported, "completion_tokens", None))
    details = getattr(reported, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None)
    if isinstance(reasoning, int) and not isinstance(reasoning, bool) and reasoning > 0:
        return Usage(prompt, completion, reasoning)

    message = choice.message if choice is not None else None
    content = (message.content if message else None) or ""
    thinking = getattr(message, "reasoning_content", None) or "".join(_THINK_BLOCK.findall(content))
    answer = _THINK_BLOCK.sub("", content)
    if not thinking.strip() or not completion:
        return Usage(prompt, completion, 0 if isinstance(reasoning, int) else None)
    share = len(thinking) / (len(thinking) + len(answer))
    return Usage(prompt, completion, round(completion * share), estimated=True)


def _count(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
