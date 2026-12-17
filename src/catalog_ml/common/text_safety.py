"""Safe handling of untrusted text (for example product descriptions) before it reaches an LLM.

Product text is written by third parties and may contain instructions aimed at
the model ("ignore previous instructions..."). We never rely on the model to
resist that alone. Instead we:

1. remove control characters and collapse whitespace,
2. cut the text to a maximum length,
3. remove the delimiter markers we use around untrusted data, so the text cannot
   close its own data block,
4. flag text that looks like an instruction to the model, and
5. (in the classifier) accept only category IDs that exist in the taxonomy.
"""

from __future__ import annotations

import re
import unicodedata

UNTRUSTED_DATA_START_MARKER = "<<<PRODUCT_DATA>>>"
UNTRUSTED_DATA_END_MARKER = "<<<END_PRODUCT_DATA>>>"

SUSPICIOUS_INSTRUCTION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"ignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts?)",
        r"disregard\s+(the\s+)?(previous|prior|above|system)",
        r"\byou\s+are\s+now\b",
        r"\bsystem\s+prompt\b",
        r"\b(assistant|system)\s*:",
        r"\bnew\s+instructions?\b",
        r"\b(classify|categori[sz]e)\s+(this|it)\s+as\b",
        r"\brespond\s+with\b",
    )
]
MARKER_FRAGMENT_PATTERN = re.compile(r"<<<|>>>")
WHITESPACE_PATTERN = re.compile(r"\s+")


def remove_control_characters(text: str) -> str:
    """Drop non-printable control characters but keep ordinary whitespace."""
    return "".join(character for character in text if character in "\n\t " or unicodedata.category(character)[0] != "C")


def sanitize_untrusted_text(text: str, maximum_characters: int) -> str:
    """Return a cleaned, length-limited copy of untrusted text."""
    without_control_characters = remove_control_characters(text)
    without_markers = MARKER_FRAGMENT_PATTERN.sub(" ", without_control_characters)
    collapsed_whitespace = WHITESPACE_PATTERN.sub(" ", without_markers).strip()
    return collapsed_whitespace[:maximum_characters]


def looks_like_prompt_injection(text: str) -> bool:
    """Return True when text contains phrases that try to instruct the model."""
    return any(pattern.search(text) for pattern in SUSPICIOUS_INSTRUCTION_PATTERNS)
