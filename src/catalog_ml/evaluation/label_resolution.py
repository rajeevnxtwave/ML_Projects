"""Carry evaluation labels forward when the taxonomy changes.

Labels in the sample set refer to the seed taxonomy. After approved changes:

* merge: a label on a merged-away category moves to the target category;
* split: no change needed, because predicting a new child of the labelled
  category already counts as correct (see ``is_prediction_correct``);
* add: a product labelled "no category" moves to the new category only if a
  reviewer approved that category with this product in its evidence. Products
  that had a real label keep it.
"""

from __future__ import annotations

from catalog_ml.classifier.schemas import LabeledProduct
from catalog_ml.taxonomy.models import AddCategoryOperation, ChangeSet, MergeCategoriesOperation, ReviewStatus


def apply_change_set_to_labels(expected_labels: dict[str, str | None], change_set: ChangeSet) -> None:
    """Update labels in place for the approved proposals of one applied change set."""
    for proposal in change_set.proposals:
        if proposal.review_status != ReviewStatus.APPROVED:
            continue
        operation = proposal.operation
        if isinstance(operation, MergeCategoriesOperation):
            for product_id, label in expected_labels.items():
                if label in operation.source_category_ids:
                    expected_labels[product_id] = operation.target_category_id
        if isinstance(operation, AddCategoryOperation) and proposal.created_category_ids:
            new_category_id = proposal.created_category_ids[0]
            for product_id in proposal.evidence.supporting_product_ids:
                if product_id in expected_labels and expected_labels[product_id] is None:
                    expected_labels[product_id] = new_category_id


def resolve_expected_labels(labeled_products: list[LabeledProduct], change_sets_in_lineage: list[ChangeSet]) -> dict[str, str | None]:
    """Return product ID -> expected category ID for a taxonomy version built from these change sets (oldest first)."""
    expected_labels = {product.product_id: product.expected_category_id for product in labeled_products}
    for change_set in change_sets_in_lineage:
        apply_change_set_to_labels(expected_labels, change_set)
    return expected_labels
