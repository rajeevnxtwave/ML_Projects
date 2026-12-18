"""Concrete LLM providers.

* ``OpenAICompatibleProvider``: any server that speaks the OpenAI chat completions
  API, including local open-model servers such as Ollama, vLLM and llama.cpp.
* ``AnthropicProvider``: the Anthropic Messages API.
* ``TransformersLocalProvider``: an open instruct model run in-process with
  Hugging Face Transformers (CPU friendly, no server needed).
* ``FakeProvider``: deterministic, offline provider for tests and dry runs.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import httpx

from catalog_ml.common.config import LLMSettings
from catalog_ml.common.llm.base import (
    ChatMessage,
    LLMPermanentError,
    LLMProvider,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTransientError,
    TokenLogProbability,
)
from catalog_ml.common.logging_setup import get_logger

logger = get_logger(__name__)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2023-06-01"
RETRYABLE_STATUS_CODES = {408, 409, 500, 502, 503, 504, 529}
MAX_RETURNED_TOKEN_LOG_PROBABILITIES = 64


def parse_retry_after_header(response: httpx.Response) -> float | None:
    """Return the Retry-After header in seconds, if the server sent one."""
    retry_after_value = response.headers.get("retry-after")
    if retry_after_value is None:
        return None
    try:
        return float(retry_after_value)
    except ValueError:
        return None


def raise_for_http_error(response: httpx.Response, provider_name: str) -> None:
    """Translate an HTTP error status into the matching LLM error type."""
    if response.status_code < 400:
        return
    short_body = response.text[:300]
    if response.status_code == 429:
        raise LLMRateLimitError(f"{provider_name} rate limit: {short_body}", parse_retry_after_header(response))
    if response.status_code in RETRYABLE_STATUS_CODES:
        raise LLMTransientError(f"{provider_name} returned HTTP {response.status_code}: {short_body}")
    raise LLMPermanentError(f"{provider_name} returned HTTP {response.status_code}: {short_body}")


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_seconds: float, provider_name: str) -> dict[str, Any]:
    """POST a JSON payload and return the decoded JSON body, mapping failures to LLM errors."""
    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=timeout_seconds)
    except httpx.TimeoutException as error:
        raise LLMTransientError(f"{provider_name} request timed out after {timeout_seconds}s") from error
    except httpx.TransportError as error:
        raise LLMTransientError(f"{provider_name} connection failed: {error}") from error
    raise_for_http_error(response, provider_name)
    return response.json()


class OpenAICompatibleProvider(LLMProvider):
    """Provider for OpenAI-style ``/chat/completions`` endpoints (hosted or local)."""

    provider_name = "openai_compatible"

    def __init__(self, model_name: str, base_url: str, api_key: str | None, timeout_seconds: float) -> None:
        super().__init__(model_name)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Call the chat completions endpoint once."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_name,
            "messages": [message.model_dump() for message in request.messages],
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
        }
        if request.return_token_log_probabilities:
            payload["logprobs"] = True
        started_at = time.perf_counter()
        body = post_json(f"{self.base_url}/chat/completions", headers, payload, self.timeout_seconds, self.provider_name)
        try:
            completion_text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise LLMTransientError(f"Unexpected response shape from {self.provider_name}: {str(body)[:300]}") from error
        usage = body.get("usage") or {}
        return LLMResponse(
            text=completion_text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_seconds=time.perf_counter() - started_at,
            token_log_probabilities=parse_openai_token_log_probabilities(body),
        )


def parse_openai_token_log_probabilities(body: dict[str, Any]) -> list[TokenLogProbability]:
    """Read ``choices[0].logprobs.content`` from an OpenAI-style response, if present."""
    try:
        token_entries = body["choices"][0]["logprobs"]["content"] or []
    except (KeyError, IndexError, TypeError):
        return []
    parsed_tokens: list[TokenLogProbability] = []
    for token_entry in token_entries[:MAX_RETURNED_TOKEN_LOG_PROBABILITIES]:
        try:
            parsed_tokens.append(TokenLogProbability(token_text=str(token_entry["token"]), log_probability=min(0.0, float(token_entry["logprob"]))))
        except (KeyError, TypeError, ValueError):
            return []
    return parsed_tokens


class AnthropicProvider(LLMProvider):
    """Provider for the Anthropic Messages API."""

    provider_name = "anthropic"

    def __init__(self, model_name: str, api_key: str, timeout_seconds: float, base_url: str | None = None) -> None:
        super().__init__(model_name)
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.api_url = base_url or ANTHROPIC_API_URL

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Call the Messages API once."""
        system_text = "\n\n".join(message.content for message in request.messages if message.role == "system")
        conversation = [message.model_dump() for message in request.messages if message.role != "system"]
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": conversation,
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
        }
        if system_text:
            payload["system"] = system_text
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
            "content-type": "application/json",
        }
        started_at = time.perf_counter()
        body = post_json(self.api_url, headers, payload, self.timeout_seconds, self.provider_name)
        text_blocks = [block.get("text", "") for block in body.get("content", []) if block.get("type") == "text"]
        usage = body.get("usage") or {}
        return LLMResponse(
            text="".join(text_blocks),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_seconds=time.perf_counter() - started_at,
        )


class TransformersLocalProvider(LLMProvider):
    """Runs an open instruct model in-process with Hugging Face Transformers.

    The model is loaded lazily on first use. Generation is greedy when the
    temperature is zero, so results are deterministic on the same hardware.
    """

    provider_name = "transformers_local"

    def __init__(self, model_name: str, device: str = "cpu", torch_threads: int | None = None) -> None:
        super().__init__(model_name)
        self.device = device
        self.torch_threads = torch_threads
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._generate_lock = threading.Lock()

    def _load_model(self) -> None:
        """Load the tokenizer and model the first time they are needed."""
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if self.torch_threads:
                torch.set_num_threads(self.torch_threads)
            logger.info("Loading local model %s on %s", self.model_name, self.device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.float32)
            self._model.to(self.device)
            self._model.eval()

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a completion locally."""
        import torch

        try:
            self._load_model()
        except OSError as error:
            raise LLMPermanentError(f"Could not load local model {self.model_name}: {error}") from error
        chat_messages = [message.model_dump() for message in request.messages]
        prompt_text = self._tokenizer.apply_chat_template(chat_messages, tokenize=False, add_generation_prompt=True)
        answer_prefix = request.assistant_prefix or ""
        prompt_text += answer_prefix
        encoded_prompt = self._tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_token_count = int(encoded_prompt["input_ids"].shape[1])
        generation_options: dict[str, Any] = {"max_new_tokens": request.max_output_tokens, "do_sample": request.temperature > 0}
        if request.temperature > 0:
            generation_options["temperature"] = request.temperature
        started_at = time.perf_counter()
        with self._generate_lock, torch.inference_mode():
            generation_output = self._model.generate(
                **encoded_prompt,
                **generation_options,
                pad_token_id=self._tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=request.return_token_log_probabilities,
            )
        new_token_ids = generation_output.sequences[0][prompt_token_count:]
        completion_text = answer_prefix + self._tokenizer.decode(new_token_ids, skip_special_tokens=True)
        token_log_probabilities = self._token_log_probabilities(new_token_ids, generation_output.scores) if request.return_token_log_probabilities else []
        return LLMResponse(
            text=completion_text,
            input_tokens=prompt_token_count,
            output_tokens=int(new_token_ids.shape[0]),
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_seconds=time.perf_counter() - started_at,
            token_log_probabilities=token_log_probabilities,
        )

    def _token_log_probabilities(self, new_token_ids: Any, step_scores: Any) -> list[TokenLogProbability]:
        """Turn the per-step logits from ``generate`` into token log probabilities.

        With greedy decoding the scores are the raw logits, so the log-softmax is
        the model's own probability for each chosen token.
        """
        import torch

        token_log_probabilities: list[TokenLogProbability] = []
        for token_id, logits in zip(new_token_ids[:MAX_RETURNED_TOKEN_LOG_PROBABILITIES], step_scores, strict=False):
            log_probability = float(torch.log_softmax(logits[0].float(), dim=-1)[int(token_id)])
            token_text = self._tokenizer.decode([int(token_id)], skip_special_tokens=True)
            token_log_probabilities.append(TokenLogProbability(token_text=token_text, log_probability=min(0.0, log_probability)))
        return token_log_probabilities


FakeResponder = Callable[[LLMRequest], str]
FakeTokenLogProbabilityResponder = Callable[[LLMRequest, str], list[TokenLogProbability]]


def default_fake_responder(request: LLMRequest) -> str:
    """Answer every request with an empty JSON object."""
    return "{}"


class FakeProvider(LLMProvider):
    """Deterministic offline provider. Tests pass a ``responder`` to script answers."""

    provider_name = "fake"

    def __init__(
        self,
        model_name: str = "fake-model",
        responder: FakeResponder | None = None,
        token_log_probability_responder: FakeTokenLogProbabilityResponder | None = None,
    ) -> None:
        super().__init__(model_name)
        self.responder = responder or default_fake_responder
        self.token_log_probability_responder = token_log_probability_responder
        self.received_requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Return the scripted answer and record the request."""
        self.received_requests.append(request)
        completion_text = self.responder(request)
        wants_log_probabilities = request.return_token_log_probabilities and self.token_log_probability_responder is not None
        return LLMResponse(
            text=completion_text,
            input_tokens=count_words_in_messages(request.messages),
            output_tokens=len(completion_text.split()),
            provider_name=self.provider_name,
            model_name=self.model_name,
            token_log_probabilities=self.token_log_probability_responder(request, completion_text) if wants_log_probabilities else [],
        )


def count_words_in_messages(messages: list[ChatMessage]) -> int:
    """Rough token estimate used by the fake provider."""
    return sum(len(message.content.split()) for message in messages)


def build_provider(llm_settings: LLMSettings) -> LLMProvider:
    """Create the provider named in the settings."""
    api_key = llm_settings.api_key.get_secret_value() if llm_settings.api_key else None
    if llm_settings.provider == "fake":
        return FakeProvider(llm_settings.model_name)
    if llm_settings.provider == "transformers_local":
        return TransformersLocalProvider(llm_settings.model_name, llm_settings.local_device, llm_settings.local_torch_threads)
    if llm_settings.provider == "openai_compatible":
        if not llm_settings.base_url:
            raise LLMPermanentError("llm.base_url is required for the openai_compatible provider.")
        return OpenAICompatibleProvider(llm_settings.model_name, llm_settings.base_url, api_key, llm_settings.timeout_seconds)
    if llm_settings.provider == "anthropic":
        if not api_key:
            raise LLMPermanentError("Set CATALOG_ML_LLM__API_KEY to use the anthropic provider.")
        return AnthropicProvider(llm_settings.model_name, api_key, llm_settings.timeout_seconds, llm_settings.base_url)
    raise LLMPermanentError(f"Unknown LLM provider: {llm_settings.provider}")
