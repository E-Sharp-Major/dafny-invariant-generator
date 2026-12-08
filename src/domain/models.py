from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    """One chat message sent to the LLM"""

    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class GenParams:
    """Generation parameters for a single LLM request"""

    model: str
    temperature: float = 0.2
    max_tokens: int | None = None
    ttl: int | None = None


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts of one or more model requests

    ``completion_tokens`` is everything the model generated, thinking included.
    ``reasoning_tokens`` is the thinking part of it, None when the server does not
    say. ``estimated`` marks a thinking count that was derived from text lengths
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int | None = None
    estimated: bool = False

    @property
    def answer_tokens(self) -> int:
        return self.completion_tokens - (self.reasoning_tokens or 0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "Usage") -> "Usage":
        if self.reasoning_tokens is None and other.reasoning_tokens is None:
            reasoning = None
        else:
            reasoning = (self.reasoning_tokens or 0) + (other.reasoning_tokens or 0)
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            reasoning,
            self.estimated or other.estimated,
        )


@dataclass(frozen=True, slots=True)
class Completion:
    """A model reply with what the request cost"""

    text: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class GenerateInvariantResult:
    """The raw invariant text produced by the model"""

    result: str


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of one Dafny verification run"""

    ok: bool
    errors: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """A model known to the LLM server and whether it currently occupies memory"""

    id: str
    loaded: bool

@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Generic provider configuration, each provider takes what it needs

    ``base_url`` None means the provider's own default. Anything provider-specific
    goes into ``options`` (``--provider-option key=value``), so ``Settings`` never
    grows a field for a single provider. Secrets such as API keys are not passed
    here, a provider reads them from its own environment variable
    """

    base_url: str | None = None
    timeout: float = 120.0
    options: Mapping[str, str] = field(default_factory=dict)