"""Metrics for product classification against a labelled sample.

Products are of two kinds:

* labelled products, whose correct category exists in the seed taxonomy. Accuracy,
  hierarchical accuracy and calibration are measured on these. When a category
  was split after the labels were written, predicting one of its new children
  counts as correct; merges are handled by ``label_resolution``.
* gap products, for which the seed taxonomy has no fitting category (label ``None``).
  For these we report whether the classifier left them unplaced (correct for the
  seed taxonomy), placed them in a category created later by an approved change,
  or forced them into an existing category (wrong).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from pydantic import BaseModel, Field

from catalog_ml.taxonomy.models import TaxonomyVersion

NO_CATEGORY_LABEL = "__no_category__"


class LabeledPrediction(BaseModel):
    """One product's expected label, prediction and confidence."""

    product_id: str
    expected_category_id: str | None
    predicted_category_id: str | None
    confidence: float = Field(ge=0, le=1)
    model_stated_confidence: float | None = Field(default=None, ge=0, le=1)
    is_fallback: bool = False


class PerCategoryMetrics(BaseModel):
    """Precision, recall and F1 for one category (or for 'no category')."""

    category_id: str
    category_name: str
    support: int
    predicted_count: int
    precision: float
    recall: float
    f1: float


class CalibrationBin(BaseModel):
    """One bin of a reliability diagram."""

    lower_bound: float
    upper_bound: float
    count: int
    mean_confidence: float | None
    accuracy: float | None


class GapProductSummary(BaseModel):
    """What happened to products that had no fitting category in the seed taxonomy."""

    gap_product_count: int
    left_unplaced: int
    placed_in_new_category: int
    placed_in_existing_category: int


class StatedConfidenceCalibration(BaseModel):
    """Calibration of the confidence the model wrote in its answer, for comparison with the confidence used."""

    expected_calibration_error: float
    brier_score: float
    mean_confidence: float


class ClassificationReport(BaseModel):
    """All classification metrics for one taxonomy version."""

    taxonomy_version_number: int
    product_count: int
    labelled_product_count: int
    accuracy: float
    parent_level_accuracy: float
    top_level_accuracy: float
    no_category_precision: float
    no_category_recall: float
    fallback_rate: float
    expected_calibration_error: float
    brier_score: float
    mean_confidence: float
    stated_confidence_comparison: StatedConfidenceCalibration | None = None
    per_category: list[PerCategoryMetrics]
    calibration_bins: list[CalibrationBin]
    gap_products: GapProductSummary


def safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator / denominator, or 0.0 when the denominator is zero."""
    return numerator / denominator if denominator else 0.0


def is_prediction_correct(expected_category_id: str | None, predicted_category_id: str | None, taxonomy_version: TaxonomyVersion) -> bool:
    """Exact match, or the prediction is a more specific child of the expected category."""
    if expected_category_id is None or predicted_category_id is None:
        return expected_category_id == predicted_category_id
    if expected_category_id == predicted_category_id:
        return True
    predicted_ancestor_ids = {category.category_id for category in taxonomy_version.ancestor_path(predicted_category_id)}
    return expected_category_id in predicted_ancestor_ids


def ancestor_at_depth(category_id: str | None, depth: int, taxonomy_version: TaxonomyVersion) -> str | None:
    """Return the ancestor of a category at a given depth (0 = root), or the category itself if shallower."""
    if category_id is None:
        return None
    path = taxonomy_version.ancestor_path(category_id)
    if not path:
        return category_id
    return path[min(depth, len(path) - 1)].category_id


def parent_of_label(category_id: str | None, taxonomy_version: TaxonomyVersion) -> str | None:
    """Return the parent ID of a label, or None for roots and unknown IDs."""
    if category_id is None:
        return None
    category = taxonomy_version.get_category(category_id)
    return category.parent_id if category else None


def compute_hierarchical_accuracies(predictions: list[LabeledPrediction], taxonomy_version: TaxonomyVersion) -> tuple[float, float]:
    """Return (parent-level accuracy, top-level accuracy).

    Parent level: the prediction sits under the same parent as the label (or is
    the label itself, or a child of it). Top level: same root category.
    """
    parent_level_correct = 0
    top_level_correct = 0
    for prediction in predictions:
        expected_id, predicted_id = prediction.expected_category_id, prediction.predicted_category_id
        if expected_id is None or predicted_id is None:
            both_empty = expected_id == predicted_id
            parent_level_correct += both_empty
            top_level_correct += both_empty
            continue
        predicted_path_ids = [category.category_id for category in taxonomy_version.ancestor_path(predicted_id)]
        expected_parent_id = parent_of_label(expected_id, taxonomy_version)
        parent_level_correct += expected_id in predicted_path_ids or (expected_parent_id is not None and expected_parent_id in predicted_path_ids)
        top_level_correct += ancestor_at_depth(expected_id, 0, taxonomy_version) == ancestor_at_depth(predicted_id, 0, taxonomy_version)
    return safe_divide(parent_level_correct, len(predictions)), safe_divide(top_level_correct, len(predictions))


def compute_per_category_metrics(predictions: list[LabeledPrediction], taxonomy_version: TaxonomyVersion) -> list[PerCategoryMetrics]:
    """Precision, recall and F1 for every category that appears as a label or a prediction."""
    expected_labels = [prediction.expected_category_id or NO_CATEGORY_LABEL for prediction in predictions]
    predicted_labels = [prediction.predicted_category_id or NO_CATEGORY_LABEL for prediction in predictions]
    support_counts = Counter(expected_labels)
    predicted_counts = Counter(predicted_labels)
    correct_counts = Counter(expected for expected, predicted in zip(expected_labels, predicted_labels) if expected == predicted)
    category_metrics: list[PerCategoryMetrics] = []
    for category_id in sorted(set(expected_labels) | set(predicted_labels)):
        precision = safe_divide(correct_counts[category_id], predicted_counts[category_id])
        recall = safe_divide(correct_counts[category_id], support_counts[category_id])
        category = taxonomy_version.get_category(category_id)
        category_metrics.append(
            PerCategoryMetrics(
                category_id=category_id,
                category_name=category.name if category else ("No category" if category_id == NO_CATEGORY_LABEL else category_id),
                support=support_counts[category_id],
                predicted_count=predicted_counts[category_id],
                precision=round(precision, 4),
                recall=round(recall, 4),
                f1=round(safe_divide(2 * precision * recall, precision + recall), 4),
            )
        )
    return category_metrics


def compute_calibration(confidences: np.ndarray, correctness: np.ndarray, bin_count: int = 10) -> tuple[float, float, list[CalibrationBin]]:
    """Return expected calibration error, Brier score and reliability bins."""
    bin_edges = np.linspace(0.0, 1.0, bin_count + 1)
    calibration_bins: list[CalibrationBin] = []
    weighted_gap_sum = 0.0
    for bin_index in range(bin_count):
        lower_bound, upper_bound = bin_edges[bin_index], bin_edges[bin_index + 1]
        is_last_bin = bin_index == bin_count - 1
        in_bin = (confidences >= lower_bound) & ((confidences <= upper_bound) if is_last_bin else (confidences < upper_bound))
        bin_size = int(in_bin.sum())
        if bin_size == 0:
            calibration_bins.append(CalibrationBin(lower_bound=round(lower_bound, 2), upper_bound=round(upper_bound, 2), count=0, mean_confidence=None, accuracy=None))
            continue
        mean_confidence = float(confidences[in_bin].mean())
        bin_accuracy = float(correctness[in_bin].mean())
        weighted_gap_sum += bin_size * abs(bin_accuracy - mean_confidence)
        calibration_bins.append(
            CalibrationBin(
                lower_bound=round(lower_bound, 2),
                upper_bound=round(upper_bound, 2),
                count=bin_size,
                mean_confidence=round(mean_confidence, 4),
                accuracy=round(bin_accuracy, 4),
            )
        )
    expected_calibration_error = safe_divide(weighted_gap_sum, len(confidences))
    brier_score = float(np.mean((confidences - correctness) ** 2)) if len(confidences) else 0.0
    return expected_calibration_error, brier_score, calibration_bins


def summarize_gap_products(predictions: list[LabeledPrediction], seed_category_ids: set[str]) -> GapProductSummary:
    """Count where products without a seed-taxonomy category ended up."""
    gap_predictions = [prediction for prediction in predictions if prediction.expected_category_id is None]
    left_unplaced = sum(prediction.predicted_category_id is None for prediction in gap_predictions)
    placed_in_new = sum(prediction.predicted_category_id is not None and prediction.predicted_category_id not in seed_category_ids for prediction in gap_predictions)
    return GapProductSummary(
        gap_product_count=len(gap_predictions),
        left_unplaced=left_unplaced,
        placed_in_new_category=placed_in_new,
        placed_in_existing_category=len(gap_predictions) - left_unplaced - placed_in_new,
    )


def compute_stated_confidence_calibration(labelled_predictions: list[LabeledPrediction], correctness: np.ndarray) -> StatedConfidenceCalibration | None:
    """Calibrate the model's written confidence, when every labelled prediction has one."""
    stated_values = [prediction.model_stated_confidence for prediction in labelled_predictions]
    if not stated_values or any(value is None for value in stated_values):
        return None
    stated_confidences = np.array(stated_values, dtype=float)
    expected_calibration_error, brier_score, _ = compute_calibration(stated_confidences, correctness)
    return StatedConfidenceCalibration(
        expected_calibration_error=round(expected_calibration_error, 4),
        brier_score=round(brier_score, 4),
        mean_confidence=round(float(stated_confidences.mean()), 4),
    )


def build_classification_report(predictions: list[LabeledPrediction], taxonomy_version: TaxonomyVersion, seed_category_ids: set[str]) -> ClassificationReport:
    """Compute every classification metric for one taxonomy version."""
    labelled_predictions = [prediction for prediction in predictions if prediction.expected_category_id is not None]
    correctness = np.array([is_prediction_correct(p.expected_category_id, p.predicted_category_id, taxonomy_version) for p in labelled_predictions], dtype=float)
    confidences = np.array([prediction.confidence for prediction in labelled_predictions], dtype=float)
    parent_level_accuracy, top_level_accuracy = compute_hierarchical_accuracies(labelled_predictions, taxonomy_version)
    expected_calibration_error, brier_score, calibration_bins = compute_calibration(confidences, correctness)
    stated_confidence_comparison = compute_stated_confidence_calibration(labelled_predictions, correctness)
    no_category_expected = [p for p in predictions if p.expected_category_id is None]
    no_category_predicted = [p for p in predictions if p.predicted_category_id is None]
    no_category_both = [p for p in no_category_expected if p.predicted_category_id is None]
    return ClassificationReport(
        taxonomy_version_number=taxonomy_version.version_number,
        product_count=len(predictions),
        labelled_product_count=len(labelled_predictions),
        accuracy=round(float(correctness.mean()) if len(correctness) else 0.0, 4),
        parent_level_accuracy=round(parent_level_accuracy, 4),
        top_level_accuracy=round(top_level_accuracy, 4),
        no_category_precision=round(safe_divide(len(no_category_both), len(no_category_predicted)), 4),
        no_category_recall=round(safe_divide(len(no_category_both), len(no_category_expected)), 4),
        fallback_rate=round(safe_divide(sum(p.is_fallback for p in predictions), len(predictions)), 4),
        expected_calibration_error=round(expected_calibration_error, 4),
        brier_score=round(brier_score, 4),
        mean_confidence=round(float(confidences.mean()) if len(confidences) else 0.0, 4),
        stated_confidence_comparison=stated_confidence_comparison,
        per_category=compute_per_category_metrics(predictions, taxonomy_version),
        calibration_bins=calibration_bins,
        gap_products=summarize_gap_products(predictions, seed_category_ids),
    )
