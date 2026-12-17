"""One improvement cycle: analyze -> synthesize -> propose -> judge -> save a pending change set."""

from __future__ import annotations

from pydantic import BaseModel

from catalog_ml.classifier.schemas import ClassifiedProduct
from catalog_ml.common.config import ImprovementSettings
from catalog_ml.common.logging_setup import get_logger
from catalog_ml.improvement.findings import TaxonomyFinding, synthesize_findings
from catalog_ml.improvement.judge import ProposalJudge
from catalog_ml.improvement.product_analysis import TextEncodingFunction, run_product_analysis
from catalog_ml.improvement.proposer import ChangeProposer
from catalog_ml.improvement.structural_analysis import run_structural_analysis
from catalog_ml.taxonomy.change_sets import ChangeSetRepository, new_change_set_id
from catalog_ml.taxonomy.models import AddCategoryOperation, ChangeSet, ProposedChange, TaxonomyVersion

logger = get_logger(__name__)


class ImprovementRunResult(BaseModel):
    """The saved change set and the findings it came from."""

    change_set: ChangeSet
    findings: list[TaxonomyFinding]


def proposal_identity(proposal: ProposedChange) -> str:
    """Two proposals with the same identity would make the same change."""
    operation = proposal.operation
    if isinstance(operation, AddCategoryOperation):
        return f"add|{operation.parent_id}|{operation.new_category.name.strip().lower()}"
    return operation.model_dump_json()


def deduplicate_proposals(proposals: list[ProposedChange]) -> list[ProposedChange]:
    """Combine proposals that make the same change, pooling their evidence."""
    combined_by_identity: dict[str, ProposedChange] = {}
    for proposal in proposals:
        identity = proposal_identity(proposal)
        if identity not in combined_by_identity:
            combined_by_identity[identity] = proposal
            continue
        kept_evidence = combined_by_identity[identity].evidence
        kept_evidence.supporting_product_ids = sorted(set(kept_evidence.supporting_product_ids) | set(proposal.evidence.supporting_product_ids))
        kept_evidence.example_product_titles = list(dict.fromkeys(kept_evidence.example_product_titles + proposal.evidence.example_product_titles))
        kept_evidence.product_count = len(kept_evidence.supporting_product_ids)
        kept_evidence.summary = f"{kept_evidence.summary} {proposal.evidence.summary}"
    return list(combined_by_identity.values())


def run_improvement_cycle(
    classified_products: list[ClassifiedProduct],
    taxonomy_version: TaxonomyVersion,
    encode_texts: TextEncodingFunction,
    proposer: ChangeProposer,
    judge: ProposalJudge | None,
    change_set_repository: ChangeSetRepository,
    settings: ImprovementSettings,
) -> ImprovementRunResult:
    """Find taxonomy problems, ask the LLM for fixes, and save them for human review."""
    structural_findings = run_structural_analysis(taxonomy_version, settings)
    product_findings = run_product_analysis(classified_products, encode_texts, taxonomy_version, settings)
    findings = synthesize_findings(structural_findings, product_findings, settings.maximum_examples_per_finding)
    logger.info("Found %d taxonomy issues (%d structural, %d product-driven)", len(findings), len(structural_findings), len(product_findings))
    proposals = deduplicate_proposals(proposer.propose_all(findings, taxonomy_version))
    filtered_out = []
    if judge is not None and settings.judge_enabled:
        proposals, filtered_out = judge.filter_proposals(proposals, taxonomy_version)
    change_set = ChangeSet(
        change_set_id=new_change_set_id(),
        base_version_number=taxonomy_version.version_number,
        proposals=proposals,
        rejected_by_judge=filtered_out,
    )
    change_set_repository.save(change_set)
    logger.info("Saved change set %s with %d proposals (%d filtered out by the judge)", change_set.change_set_id, len(proposals), len(filtered_out))
    return ImprovementRunResult(change_set=change_set, findings=findings)
