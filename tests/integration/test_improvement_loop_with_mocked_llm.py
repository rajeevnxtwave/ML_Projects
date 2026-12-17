"""Integration tests for the improvement loop with a mocked LLM."""

from __future__ import annotations

from pathlib import Path

from catalog_ml.classifier.schemas import ClassificationResult, ClassificationStatus, ClassifiedProduct, LabeledProduct
from catalog_ml.common.config import Settings
from catalog_ml.common.llm import LLMClient
from catalog_ml.common.prompts import PromptLibrary
from catalog_ml.improvement.findings import FindingType
from catalog_ml.improvement.judge import ProposalJudge
from catalog_ml.improvement.pipeline import run_improvement_cycle
from catalog_ml.improvement.proposer import ChangeProposer
from catalog_ml.taxonomy.change_sets import ChangeSetRepository
from catalog_ml.taxonomy.models import AddCategoryOperation, SplitCategoryOperation, TaxonomyVersion
from catalog_ml.taxonomy.store import TaxonomyStore
from tests.conftest import hashing_encode

PET_TITLES = ["Dog Chew Toy for pet dog", "Dog Leash for pet dog", "Dog Bed for pet dog", "Dog Collar for pet dog"]
KITCHEN_GROUPS = {
    "coffee": ["Drip Coffee Maker coffee brew", "Coffee Maker programmable coffee brew", "Coffee Machine espresso coffee brew"],
    "fryer": ["Air Fryer basket fryer air", "Digital Air Fryer fryer air", "Dual Air Fryer fryer air"],
    "blender": ["Smoothie Blender blend jar", "Countertop Blender blend jar", "Personal Blender blend jar"],
}


def classified(product_id: str, title: str, category_id: str | None, version: TaxonomyVersion, confidence: float = 0.9, alternative: str | None = None) -> ClassifiedProduct:
    status = ClassificationStatus.CLASSIFIED if category_id else ClassificationStatus.NO_MATCHING_CATEGORY
    return ClassifiedProduct(
        product=LabeledProduct(product_id=product_id, title=title, description=title),
        result=ClassificationResult(
            product_id=product_id,
            status=status,
            category_id=category_id,
            confidence=confidence,
            reason="test",
            alternative_category_id=alternative,
            taxonomy_version_number=version.version_number,
            prompt_version="v1",
            model_name="fake",
        ),
    )


def build_classified_sample(version: TaxonomyVersion) -> list[ClassifiedProduct]:
    products = [classified(f"pet-{index}", title, None, version, confidence=0.3) for index, title in enumerate(PET_TITLES)]
    for group_name, titles in KITCHEN_GROUPS.items():
        products += [classified(f"{group_name}-{index}", title, "hg-11-7", version) for index, title in enumerate(titles)]
    products += [
        classified("shoe-1", "Running Shoe", "aa-8-1", version, alternative="aa-8-8"),
        classified("shoe-2", "Canvas Sneaker", "aa-8-8", version, alternative="aa-8-1"),
    ]
    return products


def test_improvement_cycle_produces_reviewable_change_set(test_settings: Settings, prompts_directory: Path, scripted_llm_client: LLMClient) -> None:
    version = TaxonomyStore(test_settings.taxonomy.store_directory).initialize_from_seed(test_settings.taxonomy.seed_taxonomy_path)
    prompt_library = PromptLibrary(prompts_directory)
    repository = ChangeSetRepository(test_settings.improvement.change_set_directory)
    run_result = run_improvement_cycle(
        build_classified_sample(version),
        version,
        hashing_encode,
        ChangeProposer(scripted_llm_client, prompt_library, test_settings.improvement, test_settings.llm),
        ProposalJudge(scripted_llm_client, prompt_library, test_settings.improvement, test_settings.llm),
        repository,
        test_settings.improvement,
    )
    finding_types = {finding.finding_type for finding in run_result.findings}
    assert {FindingType.MISSING_CATEGORY, FindingType.TOO_BROAD, FindingType.OVERLAPPING_CATEGORIES, FindingType.UNCLEAR_LABEL} <= finding_types
    overlap = next(finding for finding in run_result.findings if finding.finding_type == FindingType.OVERLAPPING_CATEGORIES)
    assert overlap.sources == ["product", "structural"], "structural and product evidence for the same pair are merged"

    saved_change_set = repository.load(run_result.change_set.change_set_id)
    assert saved_change_set.status.value == "pending_review"
    assert all(proposal.review_status.value == "pending" for proposal in saved_change_set.proposals)
    assert all(proposal.judge_score == 0.8 for proposal in saved_change_set.proposals)
    add_proposal = next(proposal for proposal in saved_change_set.proposals if isinstance(proposal.operation, AddCategoryOperation))
    assert add_proposal.evidence.product_count == len(PET_TITLES)
    assert set(add_proposal.evidence.supporting_product_ids) == {f"pet-{index}" for index in range(len(PET_TITLES))}
    assert any(isinstance(proposal.operation, SplitCategoryOperation) for proposal in saved_change_set.proposals)


def test_judge_filters_low_scoring_proposals(test_settings: Settings, prompts_directory: Path, scripted_llm_client: LLMClient) -> None:
    version = TaxonomyStore(test_settings.taxonomy.store_directory).initialize_from_seed(test_settings.taxonomy.seed_taxonomy_path)
    test_settings.improvement.judge_minimum_score = 0.95
    prompt_library = PromptLibrary(prompts_directory)
    run_result = run_improvement_cycle(
        build_classified_sample(version),
        version,
        hashing_encode,
        ChangeProposer(scripted_llm_client, prompt_library, test_settings.improvement, test_settings.llm),
        ProposalJudge(scripted_llm_client, prompt_library, test_settings.improvement, test_settings.llm),
        ChangeSetRepository(test_settings.improvement.change_set_directory),
        test_settings.improvement,
    )
    assert run_result.change_set.proposals == []
    assert len(run_result.change_set.rejected_by_judge) > 0
