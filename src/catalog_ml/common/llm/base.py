"""Provider-neutral types for talking to a large language model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """One message in a chat-style prompt."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    """Everything a provider needs to produce one completion."""

    messages: list[ChatMessage] = Field(min_length=1)
    max_output_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0)
    purpose: str = Field(description="Short label used in the usage ledger, e.g. 'classification'.")
    assistant_prefix: str | None = Field(
        default=None,
        description="Start of the answer to continue from. Used by the local provider to keep small models on format; other providers ignore it.",
    )
    return_token_log_probabilities: bool = Field(
        default=False,
        description="Ask the provider for per-token log probabilities of the answer. Providers that cannot return them leave the list empty.",
    )


class TokenLogProbability(BaseModel):
    """One generated token and the natural-log probability the model gave it."""

    token_text: str
    log_probability: float = Field(le=0)


class LLMResponse(BaseModel):
    """A completion together with its token usage."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    provider_name: str
    model_name: str
    from_cache: bool = False
    latency_seconds: float = 0.0
    token_log_probabilities: list[TokenLogProbability] = Field(
        default_factory=list,
        description="Generated tokens with their log probabilities, when requested and supported. Does not include the assistant prefix.",
    )


class LLMError(RuntimeError):
    """Base class for every LLM failure."""


class LLMTransientError(LLMError):
    """A failure that may succeed on retry (timeouts, 5xx responses, dropped connections)."""


class LLMRateLimitError(LLMTransientError):
    """The provider asked us to slow down."""

    def __init__(self, message: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class LLMPermanentError(LLMError):
    """A failure that will not succeed on retry (bad request, missing credentials)."""


class LLMOutputError(LLMError):
    """The model answered, but the answer did not match the expected schema."""


class LLMProvider(ABC):
    """Interface every LLM backend implements."""

    provider_name: str = "base"

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Produce one completion for the request or raise an ``LLMError``."""
