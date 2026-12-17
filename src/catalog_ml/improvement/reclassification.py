"""Re-classify the products affected by an applied change set and compare before and after."""

from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, Field

from catalog_ml.classifier.product_classifier import ProductClassifier
from catalog_ml.classifier.schemas import ClassificationStatus, ClassifiedProduct
from catalog_ml.improvement.product_analysis import is_unplaced
from catalog_ml.taxonomy.models import ChangeSet, ReviewStatus, TaxonomyVersion


class ProductMove(BaseModel):
    """One product whose category changed."""

    product_id: str
    title: str
    category_before: str | None
    category_after: str | None


class ReclassificationComparison(BaseModel):
    """Summary of what changed for products after a new taxonomy version."""

    version_before: int
    version_after: int
    reclassified_product_count: int
    changed_category_count: int
    newly_placed_count: int = Field(description="Products with no category before and a category after.")
    newly_unplaced_count: int = Field(description="Products with a category before and none after.")
    category_counts_before: dict[str, int]
    category_counts_after: dict[str, int]
    moves: list[ProductMove]


def affected_category_ids(change_set: ChangeSet) -> set[str]:
    """Every category touched by the approved proposals of a change set."""
    category_ids: set[str] = set()
    for proposal in change_set.proposals:
        if proposal.review_status != ReviewStatus.APPROVED:
            continue
        category_ids.update(proposal.evidence.affected_category_ids)
        category_ids.update(proposal.created_category_ids)
        category_ids.update(proposal.removed_category_ids)
    return category_ids


def select_products_to_reclassify(previous_results: list[ClassifiedProduct], change_set: ChangeSet, low_confidence_threshold: float) -> set[str]:
    """Products in touched categories, products cited as evidence, and products that were not placed."""
    touched_category_ids = affected_category_ids(change_set)
    evidence_product_ids = {
        product_id
        for proposal in change_set.proposals
        if proposal.review_status == ReviewStatus.APPROVED
        for product_id in proposal.evidence.supporting_product_ids
    }
    selected_ids: set[str] = set()
    for classified_product in previous_results:
        product_id = classified_product.product.product_id
        in_touched_category = classified_product.result.category_id in touched_category_ids
        if in_touched_category or product_id in evidence_product_ids or is_unplaced(classified_product, low_confidence_threshold):
            selected_ids.add(product_id)
    return selected_ids


def category_name_or_none(category_id: str | None, taxonomy_version: TaxonomyVersion) -> str | None:
    """Readable category path for reports."""
    if category_id is None:
        return None
    category = taxonomy_version.get_category(category_id)
    return taxonomy_version.path_text(category_id) if category else category_id


def compare_classifications(
    previous_results: list[ClassifiedProduct],
    new_results: list[ClassifiedProduct],
    reclassified_ids: set[str],
    version_before: TaxonomyVersion,
    version_after: TaxonomyVersion,
) -> ReclassificationComparison:
    """Build a before/after comparison of two classification runs."""
    previous_by_id = {classified.product.product_id: classified for classified in previous_results}
    moves: list[ProductMove] = []
    newly_placed_count = 0
    newly_unplaced_count = 0
    for new_classified in new_results:
        product_id = new_classified.product.product_id
        before_id = previous_by_id[product_id].result.category_id
        after_id = new_classified.result.category_id
        if before_id == after_id:
            continue
        newly_placed_count += before_id is None and after_id is not None
        newly_unplaced_count += before_id is not None and after_id is None
        moves.append(
            ProductMove(
                product_id=product_id,
                title=new_classified.product.title,
                category_before=category_name_or_none(before_id, version_before),
                category_after=category_name_or_none(after_id, version_after),
            )
        )
    return ReclassificationComparison(
        version_before=version_before.version_number,
        version_after=version_after.version_number,
        reclassified_product_count=len(reclassified_ids),
        changed_category_count=len(moves),
        newly_placed_count=newly_placed_count,
        newly_unplaced_count=newly_unplaced_count,
        category_counts_before=count_by_category(previous_results, version_before),
        category_counts_after=count_by_category(new_results, version_after),
        moves=moves,
    )


def count_by_category(classified_products: list[ClassifiedProduct], taxonomy_version: TaxonomyVersion) -> dict[str, int]:
    """Number of products per category path (and 'No category')."""
    counts = Counter(
        category_name_or_none(classified.result.category_id, taxonomy_version) or "No category"
        if classified.result.status != ClassificationStatus.FALLBACK
        else "Fallback (model error)"
        for classified in classified_products
    )
    return dict(sorted(counts.items()))


def reclassify_affected_products(
    previous_results: list[ClassifiedProduct],
    new_classifier: ProductClassifier,
    change_set: ChangeSet,
    low_confidence_threshold: float,
) -> tuple[list[ClassifiedProduct], set[str]]:
    """Re-run the classifier on affected products only; keep the earlier result for the rest."""
    reclassified_ids = select_products_to_reclassify(previous_results, change_set, low_confidence_threshold)
    new_results: list[ClassifiedProduct] = []
    for classified_product in previous_results:
        if classified_product.product.product_id in reclassified_ids:
            new_result = new_classifier.classify(classified_product.product)
        else:
            new_result = classified_product.result.model_copy(update={"taxonomy_version_number": new_classifier.taxonomy_version.version_number})
        new_results.append(ClassifiedProduct(product=classified_product.product, result=new_result))
    return new_results, reclassified_ids
