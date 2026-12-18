"""Unit tests for reading a model's own probability for a JSON number field."""

from __future__ import annotations

import math

import pytest

from catalog_ml.common.llm import LLMResponse, TokenLogProbability, probability_of_json_number_field
from catalog_ml.common.llm.providers import parse_openai_token_log_probabilities


def response_with_tokens(token_pairs: list[tuple[str, float]]) -> LLMResponse:
    tokens = [TokenLogProbability(token_text=text, log_probability=log_probability) for text, log_probability in token_pairs]
    return LLMResponse(text="", provider_name="test", model_name="test", token_log_probabilities=tokens)


def test_value_right_after_assistant_prefix_uses_first_tokens() -> None:
    response = response_with_tokens([("3", math.log(0.6)), (",", math.log(0.99)), (' "confidence"', 0.0)])
    probability = probability_of_json_number_field(response, "category_number", '{"category_number": ')
    assert probability == pytest.approx(0.6)


def test_multi_token_number_multiplies_probabilities() -> None:
    response = response_with_tokens([("1", math.log(0.5)), ("2", math.log(0.8)), (",", 0.0)])
    probability = probability_of_json_number_field(response, "category_number", '{"category_number": ')
    assert probability == pytest.approx(0.4)


def test_value_found_without_prefix() -> None:
    response = response_with_tokens([('{"', 0.0), ("category", 0.0), ('_number": ', 0.0), ("7", math.log(0.25)), ("}", 0.0)])
    assert probability_of_json_number_field(response, "category_number") == pytest.approx(0.25)


def test_returns_none_without_token_probabilities_or_field() -> None:
    assert probability_of_json_number_field(response_with_tokens([]), "category_number") is None
    no_field = response_with_tokens([('{"other": 1}', 0.0)])
    assert probability_of_json_number_field(no_field, "category_number") is None


def test_openai_logprobs_are_parsed_and_missing_logprobs_give_empty_list() -> None:
    body = {"choices": [{"message": {"content": "5"}, "logprobs": {"content": [{"token": "5", "logprob": -0.1}]}}]}
    parsed = parse_openai_token_log_probabilities(body)
    assert parsed == [TokenLogProbability(token_text="5", log_probability=-0.1)]
    assert parse_openai_token_log_probabilities({"choices": [{"message": {"content": "5"}}]}) == []
