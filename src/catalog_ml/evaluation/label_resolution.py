"""Carry evaluation labels forward when the taxonomy changes.

Labels in the sample set refer to the seed taxonomy. After approved changes:

* merge: a label on a merged-away category moves to the target category;
* split: no change needed, because predicting a new child of the labelled
  category already counts as correct (see ``is_prediction_correct``);
* add: labels do not change. Products with no fitting seed category are
  reported separately (see ``GapProductSummary``), because deciding whether a
  new category is right for them needs a human, not a rule.
"""

from __future__ import annotations

from catalog_ml.classifier.schemas import LabeledProduct
from catalog_ml.taxonomy.models import ChangeSet, MergeCategoriesOperation, ReviewStatus


def apply_change_set_to_labels(expected_labels: dict[str, str | None], change_set: ChangeSet) -> None:
    """Update labels in place for the approved merges of one applied change set."""
    for proposal in change_set.proposals:
        if proposal.review_status != ReviewStatus.APPROVED or not isinstance(proposal.operation, MergeCategoriesOperation):
            continue
        for product_id, label in expected_labels.items():
            if label in proposal.operation.source_category_ids:
                expected_labels[product_id] = proposal.operation.target_category_id


def resolve_expected_labels(labeled_products: list[LabeledProduct], change_sets_in_lineage: list[ChangeSet]) -> dict[str, str | None]:
    """Return product ID -> expected category ID for a taxonomy version built from these change sets (oldest first)."""
    expected_labels = {product.product_id: product.expected_category_id for product in labeled_products}
    for change_set in change_sets_in_lineage:
        apply_change_set_to_labels(expected_labels, change_set)
    return expected_labels
