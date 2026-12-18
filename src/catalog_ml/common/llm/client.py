"""The LLM client used by the rest of the code base.

It wraps any ``LLMProvider`` with caching, rate limiting, retries with
exponential backoff, usage tracking, and schema-validated JSON parsing.
Callers decide what the safe fallback is when ``LLMError`` is raised.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import RetryCallState, Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from catalog_ml.common.config import LLMSettings
from catalog_ml.common.llm.base import LLMOutputError, LLMProvider, LLMRateLimitError, LLMRequest, LLMResponse, LLMTransientError
from catalog_ml.common.llm.cache import LLMResponseCache, build_cache_key
from catalog_ml.common.llm.providers import build_provider
from catalog_ml.common.llm.usage_tracking import UsageTracker
from catalog_ml.common.logging_setup import get_logger

logger = get_logger(__name__)

SchemaType = TypeVar("SchemaType", bound=BaseModel)
JSON_CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class RequestRateLimiter:
    """Spaces out calls so that no more than ``requests_per_minute`` are sent."""

    def __init__(self, requests_per_minute: int) -> None:
        self.minimum_interval_seconds = 60.0 / requests_per_minute
        self._next_allowed_time = 0.0
        self._lock = threading.Lock()

    def wait_for_turn(self) -> None:
        """Block until the next request is allowed."""
        with self._lock:
            now = time.monotonic()
            wait_seconds = max(0.0, self._next_allowed_time - now)
            self._next_allowed_time = max(now, self._next_allowed_time) + self.minimum_interval_seconds
        if wait_seconds > 0:
            time.sleep(wait_seconds)


def extract_json_text(completion_text: str) -> str:
    """Return the JSON object inside a completion, ignoring code fences and chatter."""
    fenced_match = JSON_CODE_FENCE_PATTERN.search(completion_text)
    candidate_text = fenced_match.group(1) if fenced_match else completion_text
    first_brace = candidate_text.find("{")
    last_brace = candidate_text.rfind("}")
    if first_brace == -1 or last_brace <= first_brace:
        raise LLMOutputError(f"No JSON object found in model output: {completion_text[:200]!r}")
    return candidate_text[first_brace : last_brace + 1]


def parse_json_with_schema(completion_text: str, schema: type[SchemaType]) -> SchemaType:
    """Parse model output as JSON and validate it against a Pydantic schema."""
    json_text = extract_json_text(completion_text)
    try:
        parsed_object = json.loads(json_text)
    except json.JSONDecodeError as error:
        raise LLMOutputError(f"Model output is not valid JSON: {error}") from error
    try:
        return schema.model_validate(parsed_object)
    except ValidationError as error:
        raise LLMOutputError(f"Model output does not match {schema.__name__}: {error}") from error


class LLMClient:
    """Provider-neutral client with caching, retries, rate limiting and usage tracking."""

    def __init__(
        self,
        provider: LLMProvider,
        max_retries: int = 3,
        requests_per_minute: int = 60,
        response_cache: LLMResponseCache | None = None,
        usage_tracker: UsageTracker | None = None,
        retry_wait_multiplier_seconds: float = 1.0,
    ) -> None:
        self.provider = provider
        self.max_retries = max_retries
        self.rate_limiter = RequestRateLimiter(requests_per_minute)
        self.response_cache = response_cache
        self.usage_tracker = usage_tracker or UsageTracker(0.0, 0.0, None)
        self.retry_wait_multiplier_seconds = retry_wait_multiplier_seconds

    def _wait_before_retry(self, retry_state: RetryCallState) -> float:
        """Use exponential backoff, but honour a provider's Retry-After hint."""
        backoff_seconds = wait_exponential(multiplier=self.retry_wait_multiplier_seconds, max=30)(retry_state)
        error = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(error, LLMRateLimitError) and error.retry_after_seconds:
            return max(backoff_seconds, error.retry_after_seconds)
        return backoff_seconds

    def _call_provider_with_retries(self, request: LLMRequest) -> LLMResponse:
        """Call the provider, retrying transient failures."""
        retrying = Retrying(
            retry=retry_if_exception_type(LLMTransientError),
            stop=stop_after_attempt(self.max_retries + 1),
            wait=self._wait_before_retry,
            reraise=True,
            before_sleep=lambda state: logger.warning("LLM call failed (attempt %d), retrying: %s", state.attempt_number, state.outcome.exception() if state.outcome else ""),
        )
        for attempt in retrying:
            with attempt:
                self.rate_limiter.wait_for_turn()
                return self.provider.generate(request)
        raise LLMTransientError("Retry loop ended without a result.")  # pragma: no cover

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return a completion, from the cache when possible."""
        cache_key = build_cache_key(self.provider.provider_name, self.provider.model_name, request)
        cached_response = self.response_cache.get(cache_key) if self.response_cache else None
        if cached_response is not None:
            self.usage_tracker.record_response(request.purpose, cached_response)
            return cached_response
        try:
            response = self._call_provider_with_retries(request)
        except Exception:
            self.usage_tracker.record_failure()
            raise
        self.usage_tracker.record_response(request.purpose, response)
        if self.response_cache:
            self.response_cache.put(cache_key, response)
        return response

    def complete_json(self, request: LLMRequest, schema: type[SchemaType]) -> SchemaType:
        """Return the completion parsed and validated against ``schema``.

        Raises ``LLMOutputError`` when the model output does not fit the schema,
        and other ``LLMError`` types when the call itself fails.
        """
        parsed_answer, _ = self.complete_json_with_response(request, schema)
        return parsed_answer

    def complete_json_with_response(self, request: LLMRequest, schema: type[SchemaType]) -> tuple[SchemaType, LLMResponse]:
        """Like ``complete_json``, but also return the raw response (for token probabilities)."""
        response = self.complete(request)
        return parse_json_with_schema(response.text, schema), response


def build_llm_client(llm_settings: LLMSettings, provider: LLMProvider | None = None) -> LLMClient:
    """Create an ``LLMClient`` from settings (optionally with an injected provider)."""
    selected_provider = provider or build_provider(llm_settings)
    response_cache = LLMResponseCache(llm_settings.cache_path) if llm_settings.cache_path else None
    usage_tracker = UsageTracker(
        llm_settings.cost_per_million_input_tokens,
        llm_settings.cost_per_million_output_tokens,
        llm_settings.usage_ledger_path,
    )
    return LLMClient(
        provider=selected_provider,
        max_retries=llm_settings.max_retries,
        requests_per_minute=llm_settings.requests_per_minute,
        response_cache=response_cache,
        usage_tracker=usage_tracker,
    )
