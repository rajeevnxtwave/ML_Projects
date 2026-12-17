"""Versioned prompt templates stored as YAML files.

Each prompt lives at ``prompts/<prompt_name>/<version>.yaml`` and contains a
``system`` template, a ``user`` template, and a short ``description``. Templates
use Jinja2 with strict undefined variables, so a missing value fails loudly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined, UndefinedError
from pydantic import BaseModel

from catalog_ml.common.llm.base import ChatMessage

DEFAULT_PROMPTS_DIRECTORY = Path("prompts")


class PromptTemplateError(ValueError):
    """Raised when a prompt file is missing, malformed, or cannot be rendered."""


class PromptTemplate(BaseModel):
    """A loaded prompt template."""

    prompt_name: str
    version: str
    description: str
    system_template: str
    user_template: str
    assistant_prefix: str | None = None


class RenderedPrompt(BaseModel):
    """Chat messages ready to send, plus the optional start of the answer."""

    messages: list[ChatMessage]
    assistant_prefix: str | None = None


class PromptLibrary:
    """Loads and renders versioned prompt templates from a folder."""

    def __init__(self, prompts_directory: Path = DEFAULT_PROMPTS_DIRECTORY) -> None:
        self.prompts_directory = prompts_directory
        self._jinja_environment = Environment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=False)

    def load(self, prompt_name: str, version: str) -> PromptTemplate:
        """Load one prompt version from disk."""
        prompt_path = self.prompts_directory / prompt_name / f"{version}.yaml"
        if not prompt_path.exists():
            raise PromptTemplateError(f"Prompt not found: {prompt_path}")
        raw_prompt = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
        missing_keys = {"system", "user", "description"} - set(raw_prompt or {})
        if missing_keys:
            raise PromptTemplateError(f"Prompt {prompt_path} is missing keys: {sorted(missing_keys)}")
        return PromptTemplate(
            prompt_name=prompt_name,
            version=version,
            description=raw_prompt["description"],
            system_template=raw_prompt["system"],
            user_template=raw_prompt["user"],
            assistant_prefix=raw_prompt.get("assistant_prefix"),
        )

    def render(self, prompt_name: str, version: str, template_values: dict[str, Any]) -> RenderedPrompt:
        """Render a prompt into system and user chat messages."""
        prompt_template = self.load(prompt_name, version)
        try:
            system_text = self._jinja_environment.from_string(prompt_template.system_template).render(**template_values)
            user_text = self._jinja_environment.from_string(prompt_template.user_template).render(**template_values)
        except UndefinedError as error:
            raise PromptTemplateError(f"Prompt {prompt_name}/{version} could not be rendered: {error}") from error
        messages = [ChatMessage(role="system", content=system_text.strip()), ChatMessage(role="user", content=user_text.strip())]
        return RenderedPrompt(messages=messages, assistant_prefix=prompt_template.assistant_prefix)
