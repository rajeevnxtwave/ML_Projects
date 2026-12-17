"""Turn findings into concrete taxonomy change proposals with the LLM.

Each finding type has its own versioned prompt and answer schema. The code,
not the model, builds the final operation, so the model can only fill in
names, descriptions and choices from numbered lists.
"""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from catalog_ml.common.config import ImprovementSettings, LLMSettings
from catalog_ml.common.llm import LLMClient, LLMError, LLMRequest
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.common.prompts import PromptLibrary
from catalog_ml.common.text_safety import sanitize_untrusted_text
from catalog_ml.improvement.findings import FindingType, TaxonomyFinding
from catalog_ml.taxonomy.models import (
    AddCategoryOperation,
    Category,
    MergeCategoriesOperation,
    NewCategoryDraft,
    ProposalEvidence,
    ProposedChange,
    RenameCategoryOperation,
    SplitCategoryOperation,
    TaxonomyOperation,
    TaxonomyVersion,
    UpdateDescriptionOperation,
)

logger = get_logger(__name__)

MAXIMUM_TITLE_CHARACTERS_IN_PROMPT = 120


class MissingCategoryAnswer(BaseModel):
    """LLM answer for a missing-category finding."""

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=1000)
    examples: list[str] = Field(default_factory=list, max_length=20)
    parent_number: int = Field(ge=0)
    rationale: str = Field(default="", max_length=2000)


class TooBroadAnswer(BaseModel):
    """LLM answer for a too-broad finding."""

    new_child_categories: list[NewCategoryDraft] = Field(min_length=2, max_length=10)
    rationale: str = Field(default="", max_length=2000)


class OverlapAnswer(BaseModel):
    """LLM answer for an overlapping-categories finding."""

    action: Literal["merge", "clarify"]
    keep_number: int = Field(default=1, ge=1, le=2)
    first_new_description: str = Field(min_length=1, max_length=1000)
    second_new_description: str = Field(min_length=1, max_length=1000)
    rationale: str = Field(default="", max_length=2000)


class UnclearLabelAnswer(BaseModel):
    """LLM answer for an unclear-label finding."""

    new_name: str = Field(min_length=1, max_length=120)
    new_description: str = Field(min_length=1, max_length=1000)
    examples: list[str] = Field(default_factory=list, max_length=20)
    rationale: str = Field(default="", max_length=2000)


def new_proposal_id() -> str:
    """Return a new unique proposal ID."""
    return f"prop-{uuid.uuid4().hex[:10]}"


def safe_titles(titles: list[str]) -> list[str]:
    """Sanitize product titles before they go into a prompt."""
    return [sanitize_untrusted_text(title, MAXIMUM_TITLE_CHARACTERS_IN_PROMPT) for title in titles]


def parent_candidates(taxonomy_version: TaxonomyVersion) -> list[Category]:
    """Categories that may receive a new child: every category that already has children."""
    leaf_ids = {leaf.category_id for leaf in taxonomy_version.leaf_categories()}
    return [category for category in taxonomy_version.categories if category.category_id not in leaf_ids]


class ChangeProposer:
    """Asks the LLM for one proposal per finding and converts it into an operation."""

    def __init__(self, llm_client: LLMClient, prompt_library: PromptLibrary, improvement_settings: ImprovementSettings, llm_settings: LLMSettings) -> None:
        self.llm_client = llm_client
        self.prompt_library = prompt_library
        self.improvement_settings = improvement_settings
        self.llm_settings = llm_settings

    def propose_all(self, findings: list[TaxonomyFinding], taxonomy_version: TaxonomyVersion) -> list[ProposedChange]:
        """Return proposals for every finding (some findings may yield two proposals)."""
        proposals: list[ProposedChange] = []
        for finding in findings:
            try:
                operations, rationale = self._propose_operations(finding, taxonomy_version)
            except (LLMError, ValidationError) as error:
                logger.warning("No valid proposal for finding '%s': %s", finding.summary, error)
                continue
            for operation in operations:
                proposals.append(self._wrap_operation(operation, rationale, finding))
        return proposals

    def _wrap_operation(self, operation: TaxonomyOperation, rationale: str, finding: TaxonomyFinding) -> ProposedChange:
        """Attach evidence to an operation."""
        return ProposedChange(
            proposal_id=new_proposal_id(),
            operation=operation,
            rationale=rationale,
            evidence=ProposalEvidence(
                finding_type=finding.finding_type.value,
                summary=finding.summary,
                product_count=len(finding.supporting_product_ids),
                supporting_product_ids=finding.supporting_product_ids,
                example_product_titles=finding.example_product_titles,
                affected_category_ids=finding.category_ids,
            ),
        )

    def _propose_operations(self, finding: TaxonomyFinding, taxonomy_version: TaxonomyVersion) -> tuple[list[TaxonomyOperation], str]:
        """Dispatch to the handler for the finding type."""
        if finding.finding_type == FindingType.MISSING_CATEGORY:
            return self._propose_new_category(finding, taxonomy_version)
        if finding.finding_type == FindingType.TOO_BROAD:
            return self._propose_split(finding, taxonomy_version)
        if finding.finding_type == FindingType.OVERLAPPING_CATEGORIES:
            return self._propose_overlap_fix(finding, taxonomy_version)
        return self._propose_clearer_label(finding, taxonomy_version)

    def _ask(self, finding_type: FindingType, template_values: dict, answer_schema: type[BaseModel]) -> BaseModel:
        """Render the prompt for a finding type and return the validated answer."""
        prompt_name = f"{self.improvement_settings.proposal_prompt_name}/{finding_type.value}"
        rendered_prompt = self.prompt_library.render(prompt_name, self.improvement_settings.proposal_prompt_version, template_values)
        request = LLMRequest(
            messages=rendered_prompt.messages,
            assistant_prefix=rendered_prompt.assistant_prefix,
            max_output_tokens=max(self.llm_settings.max_output_tokens, 400),
            temperature=self.llm_settings.temperature,
            purpose=f"taxonomy_proposal_{finding_type.value}",
        )
        return self.llm_client.complete_json(request, answer_schema)

    def _propose_new_category(self, finding: TaxonomyFinding, taxonomy_version: TaxonomyVersion) -> tuple[list[TaxonomyOperation], str]:
        """Missing category -> add a category."""
        parents = parent_candidates(taxonomy_version)
        parent_rows = [{"number": number, "path_text": taxonomy_version.path_text(parent.category_id)} for number, parent in enumerate(parents, start=1)]
        answer = self._ask(
            finding.finding_type,
            {"parents": parent_rows, "product_count": len(finding.supporting_product_ids), "example_titles": safe_titles(finding.example_product_titles)},
            MissingCategoryAnswer,
        )
        parent_id = parents[answer.parent_number - 1].category_id if 1 <= answer.parent_number <= len(parents) else None
        draft = NewCategoryDraft(name=answer.name.strip(), description=answer.description.strip(), examples=answer.examples)
        return [AddCategoryOperation(parent_id=parent_id, new_category=draft)], answer.rationale

    def _propose_split(self, finding: TaxonomyFinding, taxonomy_version: TaxonomyVersion) -> tuple[list[TaxonomyOperation], str]:
        """Too broad -> split into children."""
        category = taxonomy_version.get_category(finding.category_ids[0])
        groups = [{"size": len(group.product_ids), "example_titles": safe_titles(group.example_titles)} for group in finding.product_groups]
        answer = self._ask(
            finding.finding_type,
            {"category_path": taxonomy_version.path_text(category.category_id), "category_description": category.description or "(none)", "groups": groups},
            TooBroadAnswer,
        )
        return [SplitCategoryOperation(category_id=category.category_id, new_child_categories=answer.new_child_categories)], answer.rationale

    def _propose_overlap_fix(self, finding: TaxonomyFinding, taxonomy_version: TaxonomyVersion) -> tuple[list[TaxonomyOperation], str]:
        """Overlapping -> merge, or clarify both descriptions."""
        first_category, second_category = (taxonomy_version.get_category(category_id) for category_id in finding.category_ids[:2])
        answer = self._ask(
            finding.finding_type,
            {
                "first_path": taxonomy_version.path_text(first_category.category_id),
                "first_description": first_category.description or "(none)",
                "second_path": taxonomy_version.path_text(second_category.category_id),
                "second_description": second_category.description or "(none)",
                "finding_summary": finding.summary,
                "example_titles": safe_titles(finding.example_product_titles),
            },
            OverlapAnswer,
        )
        if answer.action == "merge":
            keep_category, merge_category = (first_category, second_category) if answer.keep_number == 1 else (second_category, first_category)
            return [MergeCategoriesOperation(source_category_ids=[merge_category.category_id], target_category_id=keep_category.category_id)], answer.rationale
        return [
            UpdateDescriptionOperation(category_id=first_category.category_id, new_description=answer.first_new_description),
            UpdateDescriptionOperation(category_id=second_category.category_id, new_description=answer.second_new_description),
        ], answer.rationale

    def _propose_clearer_label(self, finding: TaxonomyFinding, taxonomy_version: TaxonomyVersion) -> tuple[list[TaxonomyOperation], str]:
        """Unclear label -> better description, and a rename only if the model chose a different name."""
        category = taxonomy_version.get_category(finding.category_ids[0])
        answer = self._ask(
            finding.finding_type,
            {
                "category_path": taxonomy_version.path_text(category.category_id),
                "category_description": category.description or "(none)",
                "finding_summary": finding.summary,
                "example_titles": safe_titles(finding.example_product_titles),
            },
            UnclearLabelAnswer,
        )
        operations: list[TaxonomyOperation] = [
            UpdateDescriptionOperation(category_id=category.category_id, new_description=answer.new_description, new_examples=answer.examples or None)
        ]
        if answer.new_name.strip().lower() != category.name.lower():
            operations.append(RenameCategoryOperation(category_id=category.category_id, new_name=answer.new_name.strip()))
        return operations, answer.rationale
