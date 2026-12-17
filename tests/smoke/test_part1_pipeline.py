"""Smoke test: run the whole Part 1 workflow on the bundled sample data with a mocked LLM."""

from __future__ import annotations

from pathlib import Path

import pytest

from catalog_ml.common.config import Settings
from catalog_ml.common.llm import LLMClient
from catalog_ml.common.prompts import PromptLibrary
from catalog_ml.improvement.workflow import TaxonomyWorkflow
from tests.conftest import hashing_encode


@pytest.mark.smoke
def test_classify_improve_review_apply_and_rollback(test_settings: Settings, prompts_directory: Path, scripted_llm_client: LLMClient) -> None:
    workflow = TaxonomyWorkflow(test_settings, llm_client=scripted_llm_client, encode_texts=hashing_encode, prompt_library=PromptLibrary(prompts_directory))
    workflow.initialize_taxonomy()

    classified_products = workflow.classify_labeled_products()
    assert len(classified_products) == len(workflow.load_labeled_products())
    report_v1 = workflow.evaluate_version(1)
    assert 0.0 <= report_v1.accuracy <= 1.0
    assert (test_settings.artifacts_directory / "reports" / "classification" / "v0001.md").exists()

    run_result = workflow.run_improvement()
    change_set = run_result.change_set
    assert change_set.proposals, "the sample data has deliberate gaps, so proposals are expected"

    repository = workflow.change_set_repository
    for proposal in change_set.proposals:
        repository.review_proposal(change_set.change_set_id, proposal.proposal_id, approve=True, reviewer="smoke-test")
    apply_result = workflow.apply_change_set(change_set.change_set_id, reviewer="smoke-test")
    assert apply_result.new_version_number == 2
    assert apply_result.comparison.reclassified_product_count > 0
    assert apply_result.report_after is not None
    assert (test_settings.artifacts_directory / "reports" / "classification" / "v0002.json").exists()

    workflow.rollback(1, actor="smoke-test", reason="checking rollback")
    assert workflow.taxonomy_store.active_version_number() == 1
    assert [entry.event.value for entry in workflow.taxonomy_store.read_changelog()] == ["created", "applied_change_set", "rolled_back"]
