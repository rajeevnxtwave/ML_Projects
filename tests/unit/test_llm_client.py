"""Unit tests for the LLM client: retries, rate limits, caching, usage tracking and JSON parsing."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from catalog_ml.common.config import LLMSettings
from catalog_ml.common.llm import (
    ChatMessage,
    FakeProvider,
    LLMClient,
    LLMOutputError,
    LLMPermanentError,
    LLMRateLimitError,
    LLMRequest,
    LLMTransientError,
    build_llm_client,
    parse_json_with_schema,
)
from catalog_ml.common.llm.cache import LLMResponseCache
from catalog_ml.common.llm.usage_tracking import UsageTracker


class SimpleAnswer(BaseModel):
    value: int


def make_request(text: str = "hello") -> LLMRequest:
    return LLMRequest(messages=[ChatMessage(role="user", content=text)], max_output_tokens=10, temperature=0.0, purpose="test")


class FailingThenSucceedingResponder:
    """Raises the given errors in order, then answers."""

    def __init__(self, errors: list[Exception], answer: str = '{"value": 1}') -> None:
        self.errors = list(errors)
        self.answer = answer
        self.call_count = 0

    def __call__(self, request: LLMRequest) -> str:
        self.call_count += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.answer


def make_client(responder, max_retries: int = 3, **client_options) -> LLMClient:
    return LLMClient(FakeProvider(responder=responder), max_retries=max_retries, requests_per_minute=100_000, retry_wait_multiplier_seconds=0.0, **client_options)


def test_transient_errors_are_retried_until_success() -> None:
    responder = FailingThenSucceedingResponder([LLMTransientError("timeout"), LLMTransientError("502")])
    response = make_client(responder).complete(make_request())
    assert response.text == '{"value": 1}'
    assert responder.call_count == 3


def test_rate_limit_error_is_retried_and_honours_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    slept_seconds: list[float] = []
    monkeypatch.setattr("time.sleep", lambda seconds: slept_seconds.append(seconds))
    responder = FailingThenSucceedingResponder([LLMRateLimitError("slow down", retry_after_seconds=0.25)])
    make_client(responder).complete(make_request())
    assert responder.call_count == 2
    assert any(seconds >= 0.25 for seconds in slept_seconds)


def test_permanent_errors_are_not_retried() -> None:
    responder = FailingThenSucceedingResponder([LLMPermanentError("bad request")])
    client = make_client(responder)
    with pytest.raises(LLMPermanentError):
        client.complete(make_request())
    assert responder.call_count == 1
    assert client.usage_tracker.totals.failed_call_count == 1


def test_retries_stop_after_the_configured_limit() -> None:
    responder = FailingThenSucceedingResponder([LLMTransientError("x")] * 5)
    with pytest.raises(LLMTransientError):
        make_client(responder, max_retries=2).complete(make_request())
    assert responder.call_count == 3


def test_cache_returns_stored_response_without_calling_provider(tmp_path: Path) -> None:
    responder = FailingThenSucceedingResponder([])
    client = make_client(responder, response_cache=LLMResponseCache(tmp_path / "cache.sqlite"))
    first_response = client.complete(make_request())
    second_response = client.complete(make_request())
    assert responder.call_count == 1
    assert not first_response.from_cache
    assert second_response.from_cache
    assert client.usage_tracker.totals.cached_call_count == 1


def test_usage_tracker_estimates_cost_and_writes_ledger(tmp_path: Path) -> None:
    ledger_path = tmp_path / "usage.jsonl"
    tracker = UsageTracker(cost_per_million_input_tokens=1.0, cost_per_million_output_tokens=2.0, ledger_path=ledger_path)
    client = make_client(FailingThenSucceedingResponder([]), usage_tracker=tracker)
    client.complete(make_request("one two three four"))
    assert tracker.totals.input_tokens == 4
    assert tracker.totals.estimated_cost_usd == pytest.approx((4 * 1.0 + 2 * 2.0) / 1_000_000)
    assert ledger_path.read_text().count("\n") == 1


@pytest.mark.parametrize(
    "completion_text",
    ['{"value": 3}', 'Sure! ```json\n{"value": 3}\n``` done', 'Answer: {"value": 3} thanks'],
)
def test_parse_json_with_schema_accepts_common_wrappings(completion_text: str) -> None:
    assert parse_json_with_schema(completion_text, SimpleAnswer).value == 3


@pytest.mark.parametrize("completion_text", ["no json here", '{"value": "not a number"}', "{broken"])
def test_parse_json_with_schema_rejects_invalid_output(completion_text: str) -> None:
    with pytest.raises(LLMOutputError):
        parse_json_with_schema(completion_text, SimpleAnswer)


def test_build_llm_client_requires_base_url_for_openai_compatible() -> None:
    with pytest.raises(LLMPermanentError):
        build_llm_client(LLMSettings(provider="openai_compatible", model_name="m", cache_path=None, usage_ledger_path=None))


def test_build_llm_client_requires_api_key_for_anthropic() -> None:
    with pytest.raises(LLMPermanentError):
        build_llm_client(LLMSettings(provider="anthropic", model_name="m", cache_path=None, usage_ledger_path=None))
