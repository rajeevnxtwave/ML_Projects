"""Read a model's own probability for one value in its JSON answer.

A model's stated confidence ("confidence": 0.95) is just more generated text,
and small models tend to say 1.0 every time. The probability the model gave to
the tokens of its answer is a better-grounded confidence signal. This module
finds the tokens that spell one JSON number field and multiplies their
probabilities.
"""

from __future__ import annotations

import math
import re

from catalog_ml.common.llm.base import LLMResponse


def build_token_spans(token_texts: list[str], start_offset: int) -> list[tuple[int, int]]:
    """Return the character span of each token in the joined text, shifted by ``start_offset``."""
    token_spans: list[tuple[int, int]] = []
    position = start_offset
    for token_text in token_texts:
        token_spans.append((position, position + len(token_text)))
        position += len(token_text)
    return token_spans


def probability_of_json_number_field(response: LLMResponse, field_name: str, assistant_prefix: str | None = None) -> float | None:
    """Return the model's probability for the digits of ``field_name`` in its answer.

    ``assistant_prefix`` is the text the answer was continued from; the returned
    tokens never include it. Returns ``None`` when the provider gave no token
    probabilities, the field is missing, or the generated tokens do not line up
    with the answer text.
    """
    if not response.token_log_probabilities:
        return None
    prefix_text = assistant_prefix or ""
    token_texts = [token.token_text for token in response.token_log_probabilities]
    generated_text = "".join(token_texts)
    full_text = prefix_text + generated_text
    field_match = re.search(rf'"{re.escape(field_name)}"\s*:\s*(\d+)', full_text)
    if field_match is None:
        return None
    value_start, value_end = field_match.span(1)
    if value_start < len(prefix_text):
        return None
    token_spans = build_token_spans(token_texts, len(prefix_text))
    overlapping_log_probabilities = [
        token.log_probability
        for token, (token_start, token_end) in zip(response.token_log_probabilities, token_spans, strict=True)
        if token_start < value_end and token_end > value_start
    ]
    if not overlapping_log_probabilities:
        return None
    return math.exp(sum(overlapping_log_probabilities))
