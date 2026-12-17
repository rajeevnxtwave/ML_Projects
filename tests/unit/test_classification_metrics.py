"""Unit tests for classification metrics and label carry-forward."""

from __future__ import annotations

import numpy as np
import pytest

from catalog_ml.classifier.schemas import LabeledProduct
from catalog_ml.evaluation.classification_metrics import (
    LabeledPrediction,
    build_classification_report,
    compute_calibration,
    is_prediction_correct,
)
from catalog_ml.evaluation.label_resolution import resolve_expected_labels
from catalog_ml.taxonomy.models import (
    AddCategoryOperation,
    Category,
    ChangeSet,
    MergeCategoriesOperation,
    NewCategoryDraft,
    ProposalEvidence,
    ProposedChange,
    ReviewStatus,
    TaxonomyVersion,
)


@pytest.fixture
def taxonomy_version() -> TaxonomyVersion:
    return TaxonomyVersion(
        version_number=1,
        categories=[
            Category(category_id="aa", name="Apparel"),
            Category(category_id="aa-8", name="Shoes", parent_id="aa"),
            Category(category_id="aa-8-1", name="Athletic Shoes", parent_id="aa-8"),
            Category(category_id="aa-8-8", name="Sneakers", parent_id="aa-8"),
            Category(category_id="hg", name="Home"),
            Category(category_id="hg-1", name="Kitchen Appliances", parent_id="hg"),
            Category(category_id="hg-1-1", name="Coffee Makers", parent_id="hg-1"),
        ],
    )


def prediction(expected: str | None, predicted: str | None, confidence: float = 0.9) -> LabeledPrediction:
    return LabeledPrediction(product_id=f"{expected}-{predicted}-{confidence}", expected_category_id=expected, predicted_category_id=predicted, confidence=confidence)


def test_prediction_of_new_child_counts_as_correct(taxonomy_version: TaxonomyVersion) -> None:
    assert is_prediction_correct("hg-1", "hg-1-1", taxonomy_version)
    assert not is_prediction_correct("hg-1-1", "hg-1", taxonomy_version)
    assert is_prediction_correct(None, None, taxonomy_version)
    assert not is_prediction_correct(None, "aa-8-1", taxonomy_version)


def test_report_accuracy_hierarchy_and_no_category(taxonomy_version: TaxonomyVersion) -> None:
    predictions = [
        prediction("aa-8-1", "aa-8-1"),  # exact
        prediction("aa-8-1", "aa-8-8"),  # wrong leaf, right parent
        prediction("aa-8-1", "hg-1"),  # wrong everywhere
        prediction(None, None),  # correct "no category"
        prediction(None, "aa-8-8"),  # missed "no category"
    ]
    report = build_classification_report(predictions, taxonomy_version)
    assert report.accuracy == pytest.approx(2 / 5)
    assert report.parent_level_accuracy == pytest.approx(3 / 5)
    assert report.top_level_accuracy == pytest.approx(3 / 5)
    assert report.no_category_recall == pytest.approx(1 / 2)
    assert report.no_category_precision == pytest.approx(1.0)
    athletic = next(metrics for metrics in report.per_category if metrics.category_id == "aa-8-1")
    assert (athletic.support, athletic.predicted_count, athletic.precision, athletic.recall) == (3, 1, 1.0, pytest.approx(1 / 3, abs=1e-4))


def test_calibration_of_perfectly_calibrated_predictions_is_zero() -> None:
    confidences = np.array([0.95, 0.95, 0.05, 0.05])
    correctness = np.array([1.0, 1.0, 0.0, 0.0])
    expected_calibration_error, brier_score, bins = compute_calibration(confidences, correctness)
    assert expected_calibration_error == pytest.approx(0.05)
    assert brier_score == pytest.approx(0.0025)
    assert sum(calibration_bin.count for calibration_bin in bins) == 4


def test_overconfident_predictions_have_high_calibration_error() -> None:
    expected_calibration_error, _, _ = compute_calibration(np.array([1.0, 1.0, 1.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]))
    assert expected_calibration_error == pytest.approx(0.75)


def test_labels_follow_merges_and_approved_additions() -> None:
    products = [
        LabeledProduct(product_id="p1", title="a", expected_category_id="aa-8-8"),
        LabeledProduct(product_id="p2", title="b", expected_category_id=None),
        LabeledProduct(product_id="p3", title="c", expected_category_id=None),
        LabeledProduct(product_id="p4", title="d", expected_category_id="aa-8-1"),
    ]
    evidence = ProposalEvidence(finding_type="missing_category", summary="s", product_count=2, supporting_product_ids=["p2", "p4"])
    change_set = ChangeSet(
        change_set_id="cs-1",
        base_version_number=1,
        proposals=[
            ProposedChange(
                proposal_id="merge",
                operation=MergeCategoriesOperation(source_category_ids=["aa-8-8"], target_category_id="aa-8-1"),
                rationale="",
                evidence=evidence,
                review_status=ReviewStatus.APPROVED,
            ),
            ProposedChange(
                proposal_id="add",
                operation=AddCategoryOperation(parent_id=None, new_category=NewCategoryDraft(name="Pets", description="Pets.")),
                rationale="",
                evidence=evidence,
                review_status=ReviewStatus.APPROVED,
                created_category_ids=["new-pets"],
            ),
        ],
    )
    labels = resolve_expected_labels(products, [change_set])
    assert labels == {"p1": "aa-8-1", "p2": "new-pets", "p3": None, "p4": "aa-8-1"}
