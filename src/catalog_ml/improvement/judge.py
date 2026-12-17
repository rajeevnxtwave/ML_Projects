"""LLM judge that scores proposals before they reach a human reviewer.

Shopify's write-up describes AI judges that filter proposals before human
review. Ours is a single general judge with one versioned prompt.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from catalog_ml.common.config import ImprovementSettings, LLMSettings
from catalog_ml.common.llm import LLMClient, LLMError, LLMRequest
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.common.prompts import PromptLibrary
from catalog_ml.common.text_safety import sanitize_untrusted_text
from catalog_ml.taxonomy.models import (
    AddCategoryOperation,
    MergeCategoriesOperation,
    ProposedChange,
    RenameCategoryOperation,
    SplitCategoryOperation,
    TaxonomyVersion,
    UpdateDescriptionOperation,
)

logger = get_logger(__name__)


class JudgeAnswer(BaseModel):
    """The JSON object the judge must return."""

    score: float = Field(ge=0, le=1)
    reason: str = Field(max_length=600)


def describe_proposal(proposal: ProposedChange, taxonomy_version: TaxonomyVersion) -> str:
    """Return a one-line, human-readable description of a proposal."""
    operation = proposal.operation
    if isinstance(operation, AddCategoryOperation):
        parent_text = taxonomy_version.path_text(operation.parent_id) if operation.parent_id else "the top level"
        return f"Add category '{operation.new_category.name}' under {parent_text}: {operation.new_category.description}"
    if isinstance(operation, SplitCategoryOperation):
        child_names = ", ".join(child.name for child in operation.new_child_categories)
        return f"Split '{taxonomy_version.path_text(operation.category_id)}' into children: {child_names}"
    if isinstance(operation, MergeCategoriesOperation):
        source_paths = ", ".join(taxonomy_version.path_text(category_id) for category_id in operation.source_category_ids)
        return f"Merge {source_paths} into '{taxonomy_version.path_text(operation.target_category_id)}'"
    if isinstance(operation, RenameCategoryOperation):
        return f"Rename '{taxonomy_version.path_text(operation.category_id)}' to '{operation.new_name}'"
    if isinstance(operation, UpdateDescriptionOperation):
        return f"Change description of '{taxonomy_version.path_text(operation.category_id)}' to: {operation.new_description}"
    return str(operation)


class ProposalJudge:
    """Scores proposals and splits them into kept and filtered-out lists."""

    def __init__(self, llm_client: LLMClient, prompt_library: PromptLibrary, improvement_settings: ImprovementSettings, llm_settings: LLMSettings) -> None:
        self.llm_client = llm_client
        self.prompt_library = prompt_library
        self.improvement_settings = improvement_settings
        self.llm_settings = llm_settings

    def score_proposal(self, proposal: ProposedChange, taxonomy_version: TaxonomyVersion) -> ProposedChange:
        """Return a copy of the proposal with the judge's score and reason filled in."""
        rendered_prompt = self.prompt_library.render(
            self.improvement_settings.judge_prompt_name,
            self.improvement_settings.judge_prompt_version,
            {
                "category_paths": [taxonomy_version.path_text(leaf.category_id) for leaf in taxonomy_version.leaf_categories()],
                "change_description": describe_proposal(proposal, taxonomy_version),
                "rationale": proposal.rationale or "(none)",
                "evidence_summary": proposal.evidence.summary,
                "product_count": proposal.evidence.product_count,
                "example_titles": [sanitize_untrusted_text(title, 120) for title in proposal.evidence.example_product_titles],
            },
        )
        request = LLMRequest(
            messages=rendered_prompt.messages,
            assistant_prefix=rendered_prompt.assistant_prefix,
            max_output_tokens=self.llm_settings.max_output_tokens,
            temperature=self.llm_settings.temperature,
            purpose="proposal_judge",
        )
        try:
            answer = self.llm_client.complete_json(request, JudgeAnswer)
        except LLMError as error:
            logger.warning("Judge failed for %s, keeping it for human review: %s", proposal.proposal_id, error)
            return proposal.model_copy(update={"judge_score": None, "judge_reason": f"Judge unavailable: {error}"[:600]})
        return proposal.model_copy(update={"judge_score": answer.score, "judge_reason": answer.reason})

    def filter_proposals(self, proposals: list[ProposedChange], taxonomy_version: TaxonomyVersion) -> tuple[list[ProposedChange], list[ProposedChange]]:
        """Return (kept, filtered out). Proposals the judge could not score are kept for a human to decide."""
        kept: list[ProposedChange] = []
        filtered_out: list[ProposedChange] = []
        for proposal in proposals:
            scored_proposal = self.score_proposal(proposal, taxonomy_version)
            if scored_proposal.judge_score is None or scored_proposal.judge_score >= self.improvement_settings.judge_minimum_score:
                kept.append(scored_proposal)
            else:
                filtered_out.append(scored_proposal)
        return kept, filtered_out
